import pandas as pd
import numpy as np
from pathlib import Path


def compute_elo_ratings(matches_df, base_elo=1500.0, k_factor=28.0, home_adv=60.0, season_decay=0.33):
    """Calculates strictly pre-match Elo ratings with between-season regression to 1500."""
    elo_dict = {}
    home_elos, away_elos = [], []
    prev_season = None

    for _, row in matches_df.iterrows():
        curr_season = row["source_file"]

        # Regress ratings 33% toward 1500 at the start of every new season
        if prev_season is not None and curr_season != prev_season:
            for team in elo_dict:
                elo_dict[team] = (1.0 - season_decay) * elo_dict[team] + season_decay * base_elo
        prev_season = curr_season

        h_team, a_team = row["HomeTeam"], row["AwayTeam"]
        h_elo = elo_dict.get(h_team, base_elo)
        a_elo = elo_dict.get(a_team, base_elo)

        home_elos.append(h_elo)
        away_elos.append(a_elo)

        exp_h = 1.0 / (1.0 + 10.0 ** ((a_elo - (h_elo + home_adv)) / 400.0))
        exp_a = 1.0 - exp_h

        if row["FTR"] == "H":
            act_h, act_a = 1.0, 0.0
        elif row["FTR"] == "A":
            act_h, act_a = 0.0, 1.0
        else:
            act_h, act_a = 0.5, 0.5

        gd = abs(row["FTHG"] - row["FTAG"])
        mult = 1.0 if gd <= 1 else (1.5 if gd == 2 else (1.75 + (gd - 3) / 8.0))

        elo_dict[h_team] = h_elo + (k_factor * mult) * (act_h - exp_h)
        elo_dict[a_team] = a_elo + (k_factor * mult) * (act_a - exp_a)

    matches_df["home_elo"] = np.round(home_elos, 2)
    matches_df["away_elo"] = np.round(away_elos, 2)
    matches_df["elo_diff"] = np.round(matches_df["home_elo"] - matches_df["away_elo"], 2)
    matches_df["elo_abs_diff"] = np.round(np.abs(matches_df["elo_diff"]), 2)

    return matches_df, elo_dict


def build_features(save_csv=True):
    """Builds the full MatchIQ feature dataset and returns (matchiq_df, team_logs, latest_elo)."""
    root_dir = Path(__file__).resolve().parent.parent
    eos_path = root_dir / "data" / "EOS"
    out_path = root_dir / "data" / "summary info" / "matchiq_training_data.csv"

    eos_files = ["E0(5).csv", "E0(4).csv", "E0(3).csv", "E0(2).csv", "E0(1).csv"]
    cols = [
        "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR",
        "HS", "AS", "HST", "AST", "B365H", "B365D", "B365A"
    ]

    dfs = []
    for fname in eos_files:
        temp = pd.read_csv(eos_path / fname, usecols=lambda c: c in cols).copy()
        temp["Date"] = pd.to_datetime(temp["Date"], dayfirst=True, format="mixed")
        temp["source_file"] = fname
        dfs.append(temp)

    matches = (
        pd.concat(dfs, ignore_index=True)
        .dropna(subset=["FTHG", "FTAG"])
        .sort_values("Date")
        .reset_index(drop=True)
    )
    matches["match_id"] = matches.index

    # Compute Responsive Dynamic Elo Ratings
    matches, latest_elo = compute_elo_ratings(matches)

    # Reshape into Team-Match logs
    home_logs = pd.DataFrame({
        "match_id": matches["match_id"], "Date": matches["Date"], "is_home": 1,
        "team": matches["HomeTeam"], "opponent": matches["AwayTeam"],
        "gf": matches["FTHG"], "ga": matches["FTAG"],
        "sf": matches["HS"], "sa": matches["AS"],
        "sotf": matches["HST"], "sota": matches["AST"],
        "shot_acc": np.where(matches["HS"] > 0, matches["HST"] / matches["HS"], 0.0),
        "result": matches["FTR"].map({"H": "W", "D": "D", "A": "L"}),
        "pts": matches["FTR"].map({"H": 3, "D": 1, "A": 0})
    })

    away_logs = pd.DataFrame({
        "match_id": matches["match_id"], "Date": matches["Date"], "is_home": 0,
        "team": matches["AwayTeam"], "opponent": matches["HomeTeam"],
        "gf": matches["FTAG"], "ga": matches["FTHG"],
        "sf": matches["AS"], "sa": matches["HS"],
        "sotf": matches["AST"], "sota": matches["HST"],
        "shot_acc": np.where(matches["AS"] > 0, matches["AST"] / matches["AS"], 0.0),
        "result": matches["FTR"].map({"A": "W", "D": "D", "H": "L"}),
        "pts": matches["FTR"].map({"A": 3, "D": 1, "H": 0})
    })

    team_logs = (
        pd.concat([home_logs, away_logs], ignore_index=True)
        .sort_values(["team", "Date"])
        .reset_index(drop=True)
    )

    team_logs["rest_days"] = (
        team_logs.groupby("team")["Date"]
        .diff().dt.days
        .fillna(7)
        .clip(upper=14)
    )

    for m in ["gf", "ga", "sf", "sotf", "sota", "shot_acc", "pts"]:
        team_logs[f"roll5_{m}"] = (
            team_logs.groupby("team")[m]
            .transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
            .round(3)
        )
        team_logs[f"roll15_{m}"] = (
            team_logs.groupby("team")[m]
            .transform(lambda s: s.shift(1).rolling(15, min_periods=1).mean())
            .round(3)
        )

    for m in ["gf", "ga", "pts"]:
        team_logs[f"venue_roll5_{m}"] = (
            team_logs.groupby(["team", "is_home"])[m]
            .transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
            .round(3)
        )

    feat_cols = ["rest_days"] + [c for c in team_logs.columns if c.startswith(("roll5_", "roll15_", "venue_roll5_"))]
    home_feats = team_logs[team_logs["is_home"] == 1][["match_id"] + feat_cols].add_prefix("home_")
    away_feats = team_logs[team_logs["is_home"] == 0][["match_id"] + feat_cols].add_prefix("away_")

    base_cols = [
        "match_id", "source_file", "Date", "HomeTeam", "AwayTeam",
        "FTHG", "FTAG", "FTR", "B365H", "B365D", "B365A",
        "home_elo", "away_elo", "elo_diff", "elo_abs_diff"
    ]

    matchiq_df = (
        matches[base_cols]
        .merge(home_feats, left_on="match_id", right_on="home_match_id")
        .merge(away_feats, left_on="match_id", right_on="away_match_id")
        .drop(columns=["home_match_id", "away_match_id"])
    )

    matchiq_df["diff_roll5_pts"] = (matchiq_df["home_roll5_pts"] - matchiq_df["away_roll5_pts"]).round(3)
    matchiq_df["diff_roll15_pts"] = (matchiq_df["home_roll15_pts"] - matchiq_df["away_roll15_pts"]).round(3)
    matchiq_df["diff_rest_days"] = matchiq_df["home_rest_days"] - matchiq_df["away_rest_days"]

    inv_sum = (1 / matchiq_df["B365H"]) + (1 / matchiq_df["B365D"]) + (1 / matchiq_df["B365A"])
    matchiq_df["prob_H"] = ((1 / matchiq_df["B365H"]) / inv_sum).round(4)
    matchiq_df["prob_D"] = ((1 / matchiq_df["B365D"]) / inv_sum).round(4)
    matchiq_df["prob_A"] = ((1 / matchiq_df["B365A"]) / inv_sum).round(4)

    matchiq_df = matchiq_df.dropna().reset_index(drop=True)

    if save_csv:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        matchiq_df.to_csv(out_path, index=False)
        print(f"[engine.py] Saved upgraded dataset: {matchiq_df.shape[0]} rows x {matchiq_df.shape[1]} columns")

    return matchiq_df, team_logs, latest_elo
