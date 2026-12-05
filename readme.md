%%writefile ../README.md
# ⚽ MatchIQ — Premier League Match & Exact Scoreline Predictor

**MatchIQ** is an end-to-end sports analytics and machine learning pipeline that forecasts English Premier League match outcomes (**1X2**), expected goals (**xG**), Over/Under 2.5 goal markets, and exact scoreline probability matrices.

Built with **Python**, **scikit-learn**, **SciPy**, **FastAPI**, and **Streamlit**, MatchIQ combines season-adjusted dynamic Elo ratings, multi-window rolling team momentum, and dual Poisson goal regressors into an interactive web application.

![MatchIQ Streamlit Dashboard](results/results.png)

---

## Key Features

* **Leakage-Free Feature Engineering (`training/engine.py`):**
  * Aggregates 5 full Premier League seasons (1,866+ chronological fixtures) into pre-match team states using strict `.shift(1)` windowing.
  * Computes **Season-Adjusted Dynamic Elo Ratings** (with 33% between-season mean reversion toward `1500`, home-field advantage, and goal-margin multipliers).
  * Tracks short-term momentum (`roll5`), long-term baseline strength (`roll15`), venue-specific form (`home`/`away`), shot accuracy (`HST / HS`), and rest days.
* **Dual Poisson Exact-Scoreline Engine (`training/poisson_model.py`):**
  * Predicts independent expected goals (\(\lambda_{\text{home}}\) and \(\lambda_{\text{away}}\)) using regularized `PoissonRegressor` pipelines.
  * Generates a 6 × 6 exact scoreline probability matrix (`0-0` to `5-5`), solving the classic football draw blind spot by summing diagonal probabilities (`0-0`, `1-1`, `2-2`, etc.).
  * Supports switching between **Pure Form & Elo (No Odds)** and **Hybrid (Form + Elo + Bookmaker Odds)** inference modes.
* **Production FastAPI Inference Server (`api/main.py`):**
  * Exposes `/teams` (live Elo standings & data freshness metadata) and `/predict` (1X2 probabilities, xG, Over/Under 2.5, top 5 exact scorelines, and a last-5-match form audit).
* **Interactive Streamlit Frontend (`frontend/app.py`):**
  * Real-time fixture simulator with probability heatmaps, recent form audit tables, and live league Elo rankings.

---

## Repository Structure

```text
PITCHIQ/
├── api/
│   └── main.py                                   # FastAPI inference service
├── data/
│   ├── EOS/                                      # Historical Premier League match CSVs (E0(1)–E0(5))
│   └── summary info/                             # Processed training & feature datasets
├── frontend/
│   └── app.py                                    # Streamlit interactive web dashboard
├── notebooks/
│   ├── pl_explore.ipynb                          # Exploratory data analysis & pitch heatmaps
│   └── training_notebook.ipynb                   # Model experimentation & artifact generation
├── results/
│   ├── results.png                               # Live Streamlit dashboard preview
│   ├── matchiq_evaluation_dashboard.png          # 4-panel model evaluation & loss curves
│   ├── man_utd_vs_arsenal_scoreline_matrix.png   # Sample Poisson exact-scoreline heatmap
│   └── model_leaderboard.csv                     # Holdout test benchmark metrics
├── training/
│   ├── engine.py                                 # Elo computation & rolling feature pipeline
│   ├── train.py                                  # 1X2 classifier benchmarking & evaluation report
│   ├── poisson_model.py                          # Dual Poisson xG & scoreline model training
│   ├── matchiq_model.joblib                      # Serialized 1X2 classification artifact
│   └── matchiq_poisson.joblib                    # Serialized Poisson scoreline artifact
├── .gitignore
└── README.md
```

---

## Model Evaluation & Benchmarks

Models are evaluated strictly chronologically—trained on historical seasons (`2021/22`–`2024/25`) and tested on the unseen holdout season (`2025/26`).

| Model | Feature Set | Holdout Accuracy | Multi-Class Log-Loss |
| :--- | :--- | :---: | :---: |
| **Random Forest** | Stats-Only (Form + Elo) | **49.47%** | 1.0312 |
| **Logistic Regression** | Hybrid (Stats + Odds) | **49.21%** | **1.0189** |
| **Baseline: Bookmaker Odds** | Market Implied Probs | 48.94% | 1.0258 |
| **Baseline: Always Home** | Naive Majority Class | 42.33% | — |

### Evaluation Dashboard & Learning Curves
![MatchIQ Evaluation Dashboard](results/matchiq_evaluation_dashboard.png)

### Sample Exact Scoreline Forecast (Poisson Matrix)
![Man United vs Arsenal Scoreline Matrix](results/man_utd_vs_arsenal_scoreline_matrix.png)

---

## Quickstart & Local Setup

### 1. Clone the Repository & Install Dependencies
```bash
git clone https://github.com
cd PITCHIQ
pip install pandas numpy scipy scikit-learn matplotlib fastapi uvicorn streamlit requests joblib
```

### 2. Build Features & Train Models
Run the feature engineering and training scripts to generate fresh `.joblib` artifacts and evaluation plots:
```bash
python training/engine.py
python training/train.py
python training/poisson_model.py
```

### 3. Start the FastAPI Backend & Streamlit Frontend
Open **two terminal windows** at the project root:

**Terminal 1 — Start FastAPI Server (Port 8000):**
```bash
uvicorn api.main:app --reload
```
*(Interactive Swagger API docs available at `http://127.0.0`)*

**Terminal 2 — Launch Streamlit Dashboard (Port 8501):**
```bash
streamlit run frontend/app.py
```
*(Open `http://localhost:8501` in your browser)*

---

## Updating Match Data
To refresh MatchIQ with the latest Premier League matchweeks:
1. Download the updated season CSV (`E0.csv`) from [football-data.co.uk](https://football-data.co.uk).
2. Replace `data/EOS/E0(1).csv` with the updated file.
3. Re-run `python training/poisson_model.py` and restart `uvicorn api.main:app --reload`.

---

## Contributing Guidelines

Contributions, feature ideas, and bug reports are welcome! To keep the codebase clean and leak-free:

1. **Fork & Branch:** Fork the repository and create a feature branch from `main`:
   ```bash
   git checkout -b feat/your-feature-name
   ```
2. **Prevent Data Leakage:** Any new rolling or aggregated match features added to `training/engine.py` **must** use `.shift(1)` or strictly pre-kickoff timestamps so future match outcomes never leak into training rows.
3. **Verify Chronological Splits:** Never replace chronological season splits with random `train_test_split` when evaluating predictive performance.
4. **Code Style & Commits:** Follow clear, modular functions and use [Conventional Commits](https://conventionalcommits.org) (e.g., `feat(engine): add head-to-head rolling features`, `fix(api): handle missing odds gracefully`).
5. **Pull Request:** Open a Pull Request describing your changes, include updated `results/` benchmarks if model accuracy or Log-Loss changes, and ensure both FastAPI (`/docs`) and Streamlit (`frontend/app.py`) run cleanly.

---

## License
Distributed under the MIT License. See `LICENSE` for more information.
