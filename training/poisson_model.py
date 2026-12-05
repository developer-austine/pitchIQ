import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import poisson

sys.path.append(str(Path(__file__).resolve().parent))
from engine import build_features

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import accuracy_score, log_loss, f1_score, mean_absolute_error, ConfusionMatrixDisplay


def scoreline_matrix(lambda_home, lambda_away, max_goals=6):
    """Returns a (max_goals+1 x max_goals+1) exact scoreline probability matrix."""
    home_probs = poisson.pmf(np.arange(max_goals + 1), mu=lambda_home)
    away_probs = poisson.pmf(np.arange(max_goals + 1), mu=lambda_away)
    matrix = np.outer(home_probs, away_probs)
    return matrix / matrix.sum()  # Normalize to sum to 1.0


def matrix_to_1x2(matrix):
    """Extracts [P(Away), P(Draw), P(Home)] and P(Over 2.5) from a scoreline matrix."""
    p_home = np.tril(matrix, k=-1).sum()   # Home goals > Away goals (rows > cols)
    p_draw = np.trace(matrix)              # Home goals == Away goals (diagonal)
    p_away = np.triu(matrix, k=1).sum()    # Away goals > Home goals (cols > rows)

    # Over 2.5 goals probability
    idx_h, idx_a = np.indices(matrix.shape)
    p_over25 = matrix[(idx_h + idx_a) > 2.5].sum()

    return np.array([p_away, p_draw, p_home]), p_over25


def train_poisson():
    root_dir = Path(__file__).resolve().parent.parent
    results_dir = root_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load engineered features from engine.py
    df, team_logs, latest_elo = build_features(save_csv=False)

    train_df = df[df["source_file"] != "E0(1).csv"].copy()
    test_df = df[df["source_file"] == "E0(1).csv"].copy()

    exclude_cols = {
        "match_id", "source_file", "Date", "HomeTeam", "AwayTeam",
        "FTHG", "FTAG", "FTR", "B365H", "B365D", "B365A"
    }
    feature_cols = [c for c in df.columns if c not in exclude_cols]

    # 2. Fit Dual Poisson Regressors (Home Goals & Away Goals)
    home_goal_model = make_pipeline(StandardScaler(), PoissonRegressor(alpha=1.5, max_iter=1000))
    away_goal_model = make_pipeline(StandardScaler(), PoissonRegressor(alpha=1.5, max_iter=1000))

    home_goal_model.fit(train_df[feature_cols], train_df["FTHG"])
    away_goal_model.fit(train_df[feature_cols], train_df["FTAG"])

    # 3. Predict Expected Goals on 2025/26 Holdout Set
    pred_hg = home_goal_model.predict(test_df[feature_cols])
    pred_ag = away_goal_model.predict(test_df[feature_cols])

    probs_list, over25_list = [], []
    for lh, la in zip(pred_hg, pred_ag):
        mat = scoreline_matrix(lh, la)
        p_1x2, p_o25 = matrix_to_1x2(mat)
        probs_list.append(p_1x2)
        over25_list.append(p_o25)

    probs_arr = np.array(probs_list)  # Ordered ['A', 'D', 'H']
    classes = np.array(["A", "D", "H"])

    # Standard argmax vs Draw-Boosted threshold (solves the Draw blind spot)
    raw_preds = classes[np.argmax(probs_arr, axis=1)]

    # If Draw probability is within 6% of the top outcome and > 0.27, predict Draw
    boosted_preds = []
    for p_a, p_d, p_h in probs_arr:
        top_p = max(p_a, p_d, p_h)
        if p_d >= 0.27 and (top_p - p_d) <= 0.06:
            boosted_preds.append("D")
        else:
            boosted_preds.append(classes[np.argmax([p_a, p_d, p_h])])
    boosted_preds = np.array(boosted_preds)

    # 4. Print Evaluation Metrics
    y_true = test_df["FTR"].values
    print("=== MatchIQ Poisson Scoreline Model — 2025/26 Test Results ===")
    print(f"Home Goals MAE: {mean_absolute_error(test_df['FTHG'], pred_hg):.3f} goals/match")
    print(f"Away Goals MAE: {mean_absolute_error(test_df['FTAG'], pred_ag):.3f} goals/match")
    print(f"1X2 Log-Loss:   {log_loss(y_true, probs_arr, labels=['A', 'D', 'H']):.4f}")
    print(f"Raw Accuracy:   {accuracy_score(y_true, raw_preds)*100:.2f}% | Macro F1: {f1_score(y_true, raw_preds, average='macro'):.4f}")
    print(f"Draw-Tuned Acc: {accuracy_score(y_true, boosted_preds)*100:.2f}% | Macro F1: {f1_score(y_true, boosted_preds, average='macro'):.4f}")
    print(f"Draws Predicted (Draw-Tuned): {(boosted_preds == 'D').sum()} / {(y_true == 'D').sum()} actual draws")

    # 5. Save Poisson Model Artifact
    artifact_path = Path(__file__).resolve().parent / "matchiq_poisson.joblib"
    joblib.dump({
        "home_model": home_goal_model,
        "away_model": away_goal_model,
        "feature_cols": feature_cols
    }, artifact_path)
    print(f"\n[training/] Saved Poisson model -> {artifact_path}")

    return home_goal_model, away_goal_model, feature_cols, team_logs, latest_elo, y_true, boosted_preds, results_dir


def predict_exact_score(home_team, away_team, team_logs, latest_elo, home_model, away_model, feature_cols, b365_odds=(2.40, 3.40, 2.80), save_path=None):
    """Predicts xG, 1X2 odds, Over/Under 2.5, Top 5 Exact Scorelines, and plots a Scoreline Heatmap."""
    h_recent = team_logs[team_logs["team"] == home_team].tail(15)
    a_recent = team_logs[team_logs["team"] == away_team].tail(15)
    h_home_recent = team_logs[(team_logs["team"] == home_team) & (team_logs["is_home"] == 1)].tail(5)
    a_away_recent = team_logs[(team_logs["team"] == away_team) & (team_logs["is_home"] == 0)].tail(5)

    h_elo, a_elo = latest_elo.get(home_team, 1500.0), latest_elo.get(away_team, 1500.0)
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

    inv_sum = sum(1.0 / o for o in b365_odds)
    row["prob_H"], row["prob_D"], row["prob_A"] = (1.0 / b365_odds[0]) / inv_sum, (1.0 / b365_odds[1]) / inv_sum, (1.0 / b365_odds[2]) / inv_sum

    X_fix = pd.DataFrame([row])[feature_cols]
    exp_hg = home_model.predict(X_fix)[0]
    exp_ag = away_model.predict(X_fix)[0]

    mat = scoreline_matrix(exp_hg, exp_ag, max_goals=5)
    p_1x2, p_over25 = matrix_to_1x2(mat)

    # Extract Top 5 Most Likely Exact Scorelines
    scores = []
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            scores.append((f"{i}-{j}", mat[i, j] * 100))
    top_scores = sorted(scores, key=lambda x: x[1], reverse=True)[:5]

    print(f"\n=======================================================")
    print(f" MatchIQ Poisson Forecast: {home_team} vs {away_team}")
    print(f"=======================================================")
    print(f"Expected Goals (xG): {home_team} {exp_hg:.2f}  —  {exp_ag:.2f} {away_team}")
    print(f"1X2 Probabilities:   Home {p_1x2[2]*100:.1f}% | Draw {p_1x2[1]*100:.1f}% | Away {p_1x2[0]*100:.1f}%")
    print(f"Total Goals Market:  Over 2.5: {p_over25*100:.1f}% | Under 2.5: {(1-p_over25)*100:.1f}%")
    print("Top 5 Exact Scores:  " + " | ".join([f"{s} ({p:.1f}%)" for s, p in top_scores]))

    if save_path:
        fig, ax = plt.subplots(figsize=(7, 5.5))
        im = ax.imshow(mat * 100, cmap="YlGnBu")
        ax.set_xticks(range(6))
        ax.set_yticks(range(6))
        ax.set_xlabel(f"{away_team} Goals (xG: {exp_ag:.2f})", fontsize=11, fontweight="bold")
        ax.set_ylabel(f"{home_team} Goals (xG: {exp_hg:.2f})", fontsize=11, fontweight="bold")
        ax.set_title(f"Exact Scoreline Probability Matrix (%)\n{home_team} vs {away_team}", fontsize=12, fontweight="bold")

        for i in range(6):
            for j in range(6):
                val = mat[i, j] * 100
                color = "white" if val > (mat.max() * 55) else "black"
                ax.text(j, i, f"{val:.1f}%", ha="center", va="center", color=color, fontsize=9, fontweight="bold")

        plt.colorbar(im, ax=ax, label="Probability (%)")
        plt.tight_layout()
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.show()


if __name__ == "__main__":
    h_mod, a_mod, cols, team_logs, latest_elo, y_true, boosted_preds, results_dir = train_poisson()

    # Save Draw-Tuned Confusion Matrix
    fig_cm, ax_cm = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(y_true, boosted_preds, labels=["A", "D", "H"], cmap="Greens", ax=ax_cm)
    ax_cm.set_title("Poisson Model — Draw-Tuned Confusion Matrix (2025/26)")
    fig_cm.savefig(results_dir / "poisson_confusion_matrix.png", dpi=300, bbox_inches="tight")
    plt.show()

    # Forecast Man United vs Arsenal with Scoreline Heatmap
    predict_exact_score(
        "Man United", "Arsenal", team_logs, latest_elo, h_mod, a_mod, cols,
        b365_odds=(3.20, 3.50, 2.15),
        save_path=results_dir / "man_utd_vs_arsenal_scoreline_matrix.png"
    )
