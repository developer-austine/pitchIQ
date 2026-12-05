import sys
from pathlib import Path
from typing import Optional
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
TRAINING_DIR = ROOT_DIR / "training"
sys.path.insert(0, str(TRAINING_DIR))

from engine import build_features
from poisson_model import scoreline_matrix, matrix_to_1x2

app = FastAPI(title="MatchIQ Inference API", version="1.1.0")

_, TEAM_LOGS, LATEST_ELO = build_features(save_csv=False)
AVAILABLE_TEAMS = sorted(TEAM_LOGS["team"].unique().tolist())
LATEST_DATA_DATE = str(TEAM_LOGS["Date"].max().date())

CLF_ARTIFACT = joblib.load(TRAINING_DIR / "matchiq_model.joblib")
POISSON_ARTIFACT = joblib.load(TRAINING_DIR / "matchiq_poisson.joblib")


class MatchRequest(BaseModel):
    home_team: str = Field(..., example="Man United")
    away_team: str = Field(..., example="Crystal Palace")
    use_odds: bool = Field(False, description="If False, uses Pure Form & Elo without market odds.")
    home_odds: Optional[float] = Field(2.40, gt=1.0)
    draw_odds: Optional[float] = Field(3.40, gt=1.0)
    away_odds: Optional[float] = Field(2.80, gt=1.0)


def summarize_recent_form(team: str) -> dict:
    last5 = TEAM_LOGS[TEAM_LOGS["team"] == team].tail(5)
    form_str = "-".join(last5["result"].tolist())
    return {
        "team": team,
        "last_5_form": form_str,
        "last_5_points": int(last5["pts"].sum()),
        "last_5_gf": int(last5["gf"].sum()),
        "last_5_ga": int(last5["ga"].sum()),
        "last_match_date": str(last5["Date"].max().date()),
        "last_opponent": str(last5["opponent"].iloc[-1])
    }


def build_fixture_features(req: MatchRequest) -> pd.DataFrame:
    if req.home_team not in AVAILABLE_TEAMS:
        raise HTTPException(status_code=404, detail=f"Unknown home_team '{req.home_team}'.")
    if req.away_team not in AVAILABLE_TEAMS:
        raise HTTPException(status_code=404, detail=f"Unknown away_team '{req.away_team}'.")
    if req.home_team == req.away_team:
        raise HTTPException(status_code=400, detail="home_team and away_team cannot be the same.")

    h_recent = TEAM_LOGS[TEAM_LOGS["team"] == req.home_team].tail(15)
    a_recent = TEAM_LOGS[TEAM_LOGS["team"] == req.away_team].tail(15)
    h_home_recent = TEAM_LOGS[(TEAM_LOGS["team"] == req.home_team) & (TEAM_LOGS["is_home"] == 1)].tail(5)
    a_away_recent = TEAM_LOGS[(TEAM_LOGS["team"] == req.away_team) & (TEAM_LOGS["is_home"] == 0)].tail(5)

    h_elo = LATEST_ELO.get(req.home_team, 1500.0)
    a_elo = LATEST_ELO.get(req.away_team, 1500.0)
    elo_diff = h_elo - a_elo

    row = {
        "home_elo": h_elo, "away_elo": a_elo, "elo_diff": elo_diff, "elo_abs_diff": abs(elo_diff),
        "home_rest_days": 7, "away_rest_days": 7, "diff_rest_days": 0
    }

    for m in ["gf", "ga", "sf", "sotf", "sota", "shot_acc", "pts"]:
        row[f"home_roll5_{m}"] = h_recent.tail(5)[m].mean()
        row[f"home_roll15_{m}"] = h_recent[m].mean()
        row[f"away_roll5_{m}"] = a_recent.tail(5)[m].mean()
        row[f"away_roll15_{m}"] = a_recent[m].mean()

    for m in ["gf", "ga", "pts"]:
        row[f"home_venue_roll5_{m}"] = h_home_recent[m].mean()
        row[f"away_venue_roll5_{m}"] = a_away_recent[m].mean()

    row["diff_roll5_pts"] = row["home_roll5_pts"] - row["away_roll5_pts"]
    row["diff_roll15_pts"] = row["home_roll15_pts"] - row["away_roll15_pts"]

    inv_sum = (1.0 / req.home_odds) + (1.0 / req.draw_odds) + (1.0 / req.away_odds)
    row["prob_H"] = (1.0 / req.home_odds) / inv_sum
    row["prob_D"] = (1.0 / req.draw_odds) / inv_sum
    row["prob_A"] = (1.0 / req.away_odds) / inv_sum

    return pd.DataFrame([row])


@app.get("/teams")
def list_teams():
    rankings = sorted(
        [{"team": t, "elo": round(LATEST_ELO.get(t, 1500.0), 1)} for t in AVAILABLE_TEAMS],
        key=lambda x: x["elo"],
        reverse=True
    )
    return {"latest_data_date": LATEST_DATA_DATE, "teams": rankings}


@app.post("/predict")
def predict_match(req: MatchRequest):
    X_fix = build_fixture_features(req)

    # Choose Pure Form & Elo vs Hybrid (Form + Market Odds)
    if req.use_odds:
        h_mod, a_mod = POISSON_ARTIFACT["home_hybrid"], POISSON_ARTIFACT["away_hybrid"]
        p_cols = POISSON_ARTIFACT["hybrid_cols"]
        mode_label = "Hybrid (Form + Elo + Market Odds)"
    else:
        h_mod, a_mod = POISSON_ARTIFACT["home_stats"], POISSON_ARTIFACT["away_stats"]
        p_cols = POISSON_ARTIFACT["stats_cols"]
        mode_label = "Pure Form & Elo (No Odds)"

    exp_hg = float(h_mod.predict(X_fix[p_cols])[0])
    exp_ag = float(a_mod.predict(X_fix[p_cols])[0])

    mat = scoreline_matrix(exp_hg, exp_ag, max_goals=5)
    p_1x2, p_over25 = matrix_to_1x2(mat)

    scores = [
        {"score": f"{i}-{j}", "probability_pct": round(float(mat[i, j] * 100), 2)}
        for i in range(6) for j in range(6)
    ]
    top_5_scores = sorted(scores, key=lambda x: x["probability_pct"], reverse=True)[:5]

    return {
        "fixture": f"{req.home_team} vs {req.away_team}",
        "mode": mode_label,
        "latest_data_date": LATEST_DATA_DATE,
        "elo_ratings": {
            "home_elo": round(float(X_fix["home_elo"].iloc[0]), 1),
            "away_elo": round(float(X_fix["away_elo"].iloc[0]), 1)
        },
        "recent_form_audit": {
            "home": summarize_recent_form(req.home_team),
            "away": summarize_recent_form(req.away_team)
        },
        "poisson_forecast": {
            "expected_goals": {"home_xg": round(exp_hg, 2), "away_xg": round(exp_ag, 2)},
            "poisson_1x2_pct": {
                "home_win": round(float(p_1x2[2] * 100), 2),
                "draw": round(float(p_1x2[1] * 100), 2),
                "away_win": round(float(p_1x2[0] * 100), 2)
            },
            "goals_market_pct": {
                "over_2_5": round(float(p_over25 * 100), 2),
                "under_2_5": round(float((1.0 - p_over25) * 100), 2)
            },
            "top_5_exact_scores": top_5_scores
        }
    }
