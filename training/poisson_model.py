import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.stats import poisson

sys.path.append(str(Path(__file__).resolve().parent))
from engine import build_features

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import PoissonRegressor


def scoreline_matrix(lambda_home, lambda_away, max_goals=6):
    home_probs = poisson.pmf(np.arange(max_goals + 1), mu=lambda_home)
    away_probs = poisson.pmf(np.arange(max_goals + 1), mu=lambda_away)
    matrix = np.outer(home_probs, away_probs)
    return matrix / matrix.sum()


def matrix_to_1x2(matrix):
    p_home = np.tril(matrix, k=-1).sum()
    p_draw = np.trace(matrix)
    p_away = np.triu(matrix, k=1).sum()

    idx_h, idx_a = np.indices(matrix.shape)
    p_over25 = matrix[(idx_h + idx_a) > 2.5].sum()
    return np.array([p_away, p_draw, p_home]), p_over25


def train_poisson():
    df, _, _ = build_features(save_csv=True)
    train_df = df[df["source_file"] != "E0(1).csv"].copy()

    odds_cols = ["prob_H", "prob_D", "prob_A"]
    exclude_cols = {
        "match_id", "source_file", "Date", "HomeTeam", "AwayTeam",
        "FTHG", "FTAG", "FTR", "B365H", "B365D", "B365A"
    } | set(odds_cols)

    stats_cols = [c for c in df.columns if c not in exclude_cols]
    hybrid_cols = stats_cols + odds_cols

    # Train Hybrid Models (Stats + Odds)
    h_hybrid = make_pipeline(StandardScaler(), PoissonRegressor(alpha=1.5, max_iter=1000)).fit(train_df[hybrid_cols], train_df["FTHG"])
    a_hybrid = make_pipeline(StandardScaler(), PoissonRegressor(alpha=1.5, max_iter=1000)).fit(train_df[hybrid_cols], train_df["FTAG"])

    # Train Pure Form & Elo Models (No Odds)
    h_stats = make_pipeline(StandardScaler(), PoissonRegressor(alpha=1.5, max_iter=1000)).fit(train_df[stats_cols], train_df["FTHG"])
    a_stats = make_pipeline(StandardScaler(), PoissonRegressor(alpha=1.5, max_iter=1000)).fit(train_df[stats_cols], train_df["FTAG"])

    artifact_path = Path(__file__).resolve().parent / "matchiq_poisson.joblib"
    joblib.dump({
        "home_hybrid": h_hybrid,
        "away_hybrid": a_hybrid,
        "hybrid_cols": hybrid_cols,
        "home_stats": h_stats,
        "away_stats": a_stats,
        "stats_cols": stats_cols
    }, artifact_path)
    print(f"[poisson_model.py] Saved Hybrid & Pure-Form Poisson models -> {artifact_path}")


if __name__ == "__main__":
    train_poisson()
