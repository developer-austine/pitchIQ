import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.append(str(Path(__file__).resolve().parent))
from engine import build_features

from sklearn.base import clone
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, log_loss, f1_score, ConfusionMatrixDisplay


def generate_visual_report(best_model, best_name, best_cols, train_df, test_df, y_train, y_test, le, leaderboard, results_dir):
    results_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    fig.suptitle(f"MatchIQ Evaluation Report — Winning Model: {best_name}", fontsize=15, fontweight="bold", y=0.98)

    # 1. Confusion Matrix
    best_preds = best_model.predict(test_df[best_cols])
    ConfusionMatrixDisplay.from_predictions(
        y_test, best_preds, display_labels=le.classes_, cmap="Blues", ax=axes[0, 0], colorbar=False
    )
    axes[0, 0].set_title("1. Confusion Matrix (2025/26 Holdout Test)", fontsize=12, fontweight="bold")

    # 2. Chronological Log-Loss Curve
    fractions = np.linspace(0.20, 1.0, 8)
    train_losses, val_losses, sample_counts = [], [], []
    for frac in fractions:
        n_samples = int(len(train_df) * frac)
        X_sub = train_df[best_cols].iloc[:n_samples]
        y_sub = y_train.iloc[:n_samples]
        if len(np.unique(y_sub)) < 3:
            continue
        temp_model = clone(best_model)
        temp_model.fit(X_sub, y_sub)
        train_losses.append(log_loss(y_sub, temp_model.predict_proba(X_sub)))
        val_losses.append(log_loss(y_test, temp_model.predict_proba(test_df[best_cols])))
        sample_counts.append(n_samples)

    axes[0, 1].plot(sample_counts, train_losses, marker="o", linewidth=2, color="#1f77b4", label="Training Log-Loss")
    axes[0, 1].plot(sample_counts, val_losses, marker="s", linewidth=2, color="#d62728", label="Test Log-Loss (2025/26)")
    axes[0, 1].axhline(y=leaderboard.loc[leaderboard["Model"] == "Baseline: Bookmaker Odds", "Log-Loss"].values[0],
                       color="gray", linestyle="--", label="Bookmaker Benchmark")
    axes[0, 1].set_title("2. Chronological Log-Loss Curve (Lower is Better)", fontsize=12, fontweight="bold")
    axes[0, 1].set_xlabel("Chronological Training Matches")
    axes[0, 1].set_ylabel("Multi-Class Log-Loss")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # 3. Accuracy Comparison
    lb_plot = leaderboard.copy()
    lb_plot["Label"] = lb_plot["Model"] + "\n(" + lb_plot["Features"] + ")"
    lb_plot = lb_plot.sort_values("Accuracy (%)", ascending=True)
    colors = ["#2ca02c" if best_name.split(" | ")[0] in lbl and best_name.split(" | ")[1] in lbl else "#4c72b0" for lbl in lb_plot["Label"]]
    bars = axes[1, 0].barh(lb_plot["Label"], lb_plot["Accuracy (%)"], color=colors)
    axes[1, 0].set_title("3. Holdout Test Accuracy (%) Across Models", fontsize=12, fontweight="bold")
    axes[1, 0].set_xlabel("Accuracy (%)")
    axes[1, 0].set_xlim(0, max(lb_plot["Accuracy (%)"]) + 8)
    for bar in bars:
        w = bar.get_width()
        axes[1, 0].text(w + 0.6, bar.get_y() + bar.get_height() / 2, f"{w:.2f}%", va="center", fontsize=9)

    # 4. Top 12 Feature Importances
    if hasattr(best_model, "named_steps"):
        importances = np.mean(np.abs(best_model.named_steps["logisticregression"].coef_), axis=0)
        imp_title = "4. Top 12 Feature Weights (Mean |Coef|)"
    elif hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
        imp_title = "4. Top 12 Feature Importances (Gini)"
    else:
        from sklearn.inspection import permutation_importance
        importances = permutation_importance(best_model, test_df[best_cols], y_test, n_repeats=5, random_state=42).importances_mean
        imp_title = "4. Top 12 Permutation Feature Importances"

    pd.Series(importances, index=best_cols).sort_values().tail(12).plot(kind="barh", ax=axes[1, 1], color="#ff7f0e")
    axes[1, 1].set_title(imp_title, fontsize=12, fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(results_dir / "matchiq_evaluation_dashboard.png", dpi=300, bbox_inches="tight")
    print(f"[results/] Saved dashboard to: {results_dir / 'matchiq_evaluation_dashboard.png'}")
    plt.show()


def train_and_evaluate():
    root_dir = Path(__file__).resolve().parent.parent
    results_dir = root_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    df, team_logs, latest_elo = build_features(save_csv=True)

    le = LabelEncoder()
    df["target"] = le.fit_transform(df["FTR"])

    train_df = df[df["source_file"] != "E0(1).csv"].copy()
    test_df = df[df["source_file"] == "E0(1).csv"].copy()
    y_train, y_test = train_df["target"], test_df["target"]

    odds_cols = ["prob_H", "prob_D", "prob_A"]
    exclude_cols = {
        "match_id", "source_file", "Date", "HomeTeam", "AwayTeam",
        "FTHG", "FTAG", "FTR", "B365H", "B365D", "B365A", "target"
    } | set(odds_cols)
    stats_cols = [c for c in df.columns if c not in exclude_cols]
    hybrid_cols = stats_cols + odds_cols

    print(f"Train matches: {len(train_df)} | Test matches: {len(test_df)}")
    print(f"Upgraded Stats-Only Features: {len(stats_cols)} | Hybrid Features: {len(hybrid_cols)}\n")

    results = []
    bookie_probs = test_df[["prob_A", "prob_D", "prob_H"]].values
    bookie_preds = np.argmax(bookie_probs, axis=1)
    results.append({
        "Model": "Baseline: Bookmaker Odds",
        "Features": "Market Odds (3)",
        "Accuracy (%)": round(accuracy_score(y_test, bookie_preds) * 100, 2),
        "Log-Loss": round(log_loss(y_test, bookie_probs), 4),
        "Macro F1": round(f1_score(y_test, bookie_preds, average="macro"), 4)
    })

    models = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.2, random_state=42)),
        "Random Forest": RandomForestClassifier(n_estimators=400, max_depth=5, min_samples_leaf=12, random_state=42),
        "Gradient Boosting": HistGradientBoostingClassifier(max_iter=120, max_depth=3, learning_rate=0.03, l2_regularization=2.0, random_state=42)
    }

    best_model, best_cols, best_loss, best_name = None, None, float("inf"), ""

    for feat_label, cols in [("Stats-Only", stats_cols), ("Hybrid (Stats + Odds)", hybrid_cols)]:
        for model_name, model in models.items():
            model.fit(train_df[cols], y_train)
            preds = model.predict(test_df[cols])
            probs = model.predict_proba(test_df[cols])

            loss = log_loss(y_test, probs)
            results.append({
                "Model": model_name,
                "Features": feat_label,
                "Accuracy (%)": round(accuracy_score(y_test, preds) * 100, 2),
                "Log-Loss": round(loss, 4),
                "Macro F1": round(f1_score(y_test, preds, average="macro"), 4)
            })

            if loss < best_loss:
                best_loss, best_model, best_cols, best_name = loss, model, cols, f"{model_name} | {feat_label}"

    leaderboard = pd.DataFrame(results).sort_values(by=["Log-Loss", "Accuracy (%)"], ascending=[True, False]).reset_index(drop=True)
    leaderboard.to_csv(results_dir / "model_leaderboard.csv", index=False)
    print("=== Upgraded MatchIQ 2025/26 Holdout Leaderboard ===")
    print(leaderboard.to_string(index=False))

    artifact_path = Path(__file__).resolve().parent / "matchiq_model.joblib"
    joblib.dump({"model": best_model, "label_encoder": le, "feature_cols": best_cols, "model_name": best_name}, artifact_path)
    print(f"\n[training/] Saved best model ({best_name}) -> {artifact_path}")

    generate_visual_report(best_model, best_name, best_cols, train_df, test_df, y_train, y_test, le, leaderboard, results_dir)

    return best_model, le, best_cols, team_logs, latest_elo


def predict_fixture(home_team, away_team, team_logs, latest_elo, model, le, feature_cols, b365_odds=(2.40, 3.40, 2.80)):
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

    probs = model.predict_proba(pd.DataFrame([row])[feature_cols])[0]
    prob_map = dict(zip(le.classes_, probs))

    print(f"\n=== MatchIQ Prediction: {home_team} (Elo {h_elo:.0f}) vs {away_team} (Elo {a_elo:.0f}) ===")
