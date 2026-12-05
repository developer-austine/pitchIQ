import sys
from pathlib import Path
from typing import Optional
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Ensure we can import engine & poisson helpers from ../training
ROOT_DIR = Path(__file__).resolve().parent.parent
TRAINING_DIR = ROOT_DIR / "training"
sys.path.insert(0, str(TRAINING_DIR))

from engine import build_features
from poisson_model import scoreline_matrix, matrix_to_1x2

app = FastAPI(
    title="MatchIQ Inference API",
    description="Premier League match outcome (1X2), expected goals (xG), and exact scoreline prediction API.",
    version="1.0.0"
)

# LOAD MODELS & LATEST TEAM STATES AT STARTUP
_, TEAM_LOGS, LATEST_ELO = build_features(save_csv=False)
AVAILABLE_TEAMS = sorted(TEAM_LOGS["team"].unique().tolist())

CLF_ARTIFACT = joblib.load(TRAINING_DIR / "matchiq_model.joblib")
POISSON_ARTIFACT = joblib.load(TRAINING_DIR / "matchiq_poisson.joblib")

# REQUEST / RESPONSE SCHEMAS
class MatchRequest(BaseModel):
    home_team: str = Field(..., example="Man United")
    away_team: str = Field(..., example="Arsenal")
    home_odds: Optional[float] = Field(2.40, gt=1.0, example=3.20)
    draw_odds: Optional[float] = Field(3.40, gt=1.0, example=3.50)
    away_odds: Optional[float] = Field(2.80, gt=1.0, example=2.15)

# FEATURE ASSEMBLY HELPER
def build_fixture_features(req: MatchRequest) -> pd.DataFrame:
    if req.home_team not in AVAILABLE_TEAMS:
        raise HTTPException(status_code=404, detail=f"Unknown home_team '{req.home_team}'. Available: {AVAILABLE_TEAMS}")
    if req.away_team not in AVAILABLE_TEAMS:
        raise HTTPException(status_code=404, detail=f"Unknown away_team '{req.away_team}'. Available: {AVAILABLE_TEAMS}")
    if req.home_team == req.away_team:
        raise HTTPException(status_code=400, detail="home_team and away_team cannot be the same team.")

    h_recent = TEAM_LOGS[TEAM_LOGS["team"] == req.home_team].tail(15)
    a_recent = TEAM_LOGS[TEAM_LOGS["team"] == req.away_team].tail(15)
    h_home_recent = TEAM_LOGS[(TEAM_LOGS["team"] == req.home_team) & (TEAM_LOGS["is_home"] == 1)].tail(5)
    a_away_recent = TEAM_LOGS[(TEAM_LOGS["team"] == req.away_team) & (TEAM_LOGS["is_home"] == 0)].tail(5)

    h_elo = LATEST_ELO.get(req.home_team, 1500.0)
    a_elo = LATEST_ELO.get(req.away_team, 1500.0)
    elo_diff = h_elo - a_elo

    row = {
        "home_elo": h_elo,
        "away_elo": a_elo,
        "elo_diff": elo_diff,
        "elo_abs_diff": abs(elo_diff),
        "home_rest_days": 7,
        "away_rest_days": 7,
        "diff_rest_days": 0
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

# API ENDPOINTS

@app.get("/")
def health_check():
    return {
        "status": "online",
        "service": "MatchIQ Inference API",
        "classifier_model": CLF_ARTIFACT["model_name"],
        "teams_loaded": len(AVAILABLE_TEAMS)
    }


@app.get("/teams")
def list_teams():
    """Returns all valid team names and their current Elo ratings."""
    rankings = sorted(
        [{"team": t, "elo": round(LATEST_ELO.get(t, 1500.0), 1)} for t in AVAILABLE_TEAMS],
        key=lambda x: x["elo"],
        reverse=True
    )
    return {"teams": rankings}


@app.post("/predict")
def predict_match(req: MatchRequest):
    """Returns 1X2 probabilities, Expected Goals (xG), Over/Under 2.5, and Top 5 Exact Scorelines."""
    X_fix = build_fixture_features(req)

    # 1. Classifier 1X2 Prediction
    clf = CLF_ARTIFACT["model"]
    le = CLF_ARTIFACT["label_encoder"]
    clf_cols = CLF_ARTIFACT["feature_cols"]
    clf_probs = dict(zip(le.classes_, clf.predict_proba(X_fix[clf_cols])[0]))

    # 2. Poisson xG & Exact Scoreline Prediction
    p_cols = POISSON_ARTIFACT["feature_cols"]
    exp_hg = float(POISSON_ARTIFACT["home_model"].predict(X_fix[p_cols])[0])
    exp_ag = float(POISSON_ARTIFACT["away_model"].predict(X_fix[p_cols])[0])

    mat = scoreline_matrix(exp_hg, exp_ag, max_goals=5)
    p_1x2, p_over25 = matrix_to_1x2(mat)

    scores = [
        {"score": f"{i}-{j}", "probability_pct": round(float(mat[i, j] * 100), 2)}
        for i in range(6) for j in range(6)
    ]
    top_5_scores = sorted(scores, key=lambda x: x["probability_pct"], reverse=True)[:5]

    return {
        "fixture": f"{req.home_team} vs {req.away_team}",
        "elo_ratings": {
            "home_elo": round(float(X_fix["home_elo"].iloc[0]), 1),
            "away_elo": round(float(X_fix["away_elo"].iloc[0]), 1)
        },
        "classifier_1x2_pct": {
            "home_win": round(float(clf_probs["H"] * 100), 2),
            "draw": round(float(clf_probs["D"] * 100), 2),
            "away_win": round(float(clf_probs["A"] * 100), 2)
        },
        "poisson_forecast": {
            "expected_goals": {
                "home_xg": round(exp_hg, 2),
                "away_xg": round(exp_ag, 2)
            },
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
