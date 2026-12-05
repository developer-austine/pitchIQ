import requests
import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import poisson

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="MatchIQ — EPL Predictor", page_icon="⚽", layout="wide")
st.title("⚽ MatchIQ — Premier League Match & Scoreline Predictor")
st.caption("Powered by FastAPI, Dynamic Elo Ratings & Dual Poisson Expected Goals")

@st.cache_data(ttl=60)
def fetch_teams():
    res = requests.get(f"{API_URL}/teams", timeout=5)
    res.raise_for_status()
    return res.json()["teams"]


# 1. Connect to FastAPI backend
try:
    teams_data = fetch_teams()
    team_names = [t["team"] for t in teams_data]
except Exception as e:
    st.error(f"Cannot reach MatchIQ API at {API_URL}. Start it first with: `uvicorn api.main:app --reload`\n\nError: {e}")
    st.stop()


# 2. Sidebar: Matchup & Bookmaker Odds Controls
st.sidebar.header("Fixture Setup")
default_home = team_names.index("Man United") if "Man United" in team_names else 0
default_away = team_names.index("Arsenal") if "Arsenal" in team_names else 1

home_team = st.sidebar.selectbox("Home Team", team_names, index=default_home)
away_team = st.sidebar.selectbox("Away Team", team_names, index=default_away)

st.sidebar.subheader("Pre-Match Decimal Odds (Optional)")
home_odds = st.sidebar.number_input("Home Win Odds", min_value=1.01, value=3.20, step=0.05)
draw_odds = st.sidebar.number_input("Draw Odds", min_value=1.01, value=3.50, step=0.05)
away_odds = st.sidebar.number_input("Away Win Odds", min_value=1.01, value=2.15, step=0.05)

predict_btn = st.sidebar.button("Run MatchIQ Forecast", type="primary", use_container_width=True)


# 3. Main Dashboard Layout
tab_pred, tab_elo = st.tabs(["Match Forecast & Scoreline Matrix", "Live Team Elo Rankings"])

with tab_pred:
    if home_team == away_team:
        st.warning("Select two different teams in the sidebar to run a prediction.")
    elif predict_btn or True:  # Runs automatically on load & updates on click
        payload = {
            "home_team": home_team,
            "away_team": away_team,
            "home_odds": home_odds,
            "draw_odds": draw_odds,
            "away_odds": away_odds
        }
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=5)

        if response.status_code != 200:
            st.error(response.json().get("detail", "Prediction failed."))
        else:
            data = response.json()
            elo = data["elo_ratings"]
            p_1x2 = data["poisson_forecast"]["poisson_1x2_pct"]
            xg = data["poisson_forecast"]["expected_goals"]
            goals_mkt = data["poisson_forecast"]["goals_market_pct"]
            top_scores = data["poisson_forecast"]["top_5_exact_scores"]

            # Top KPI Row
            st.subheader(f"{home_team} (Elo {elo['home_elo']})  vs  {away_team} (Elo {elo['away_elo']})")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric(f"{home_team} Win", f"{p_1x2['home_win']}%", f"xG: {xg['home_xg']}")
            c2.metric("Draw", f"{p_1x2['draw']}%")
            c3.metric(f"{away_team} Win", f"{p_1x2['away_win']}%", f"xG: {xg['away_xg']}")
            c4.metric("Over 2.5 Goals", f"{goals_mkt['over_2_5']}%", f"Under 2.5: {goals_mkt['under_2_5']}%")

            st.divider()

            # Two-Column Breakdown: Exact Scoreline Heatmap & Top 5 Scorelines
            col_left, col_right = st.columns([1.4, 1])

            with col_left:
                st.markdown("#### Exact Scoreline Probability Grid (%)")
                h_probs = poisson.pmf(np.arange(6), mu=xg["home_xg"])
                a_probs = poisson.pmf(np.arange(6), mu=xg["away_xg"])
                mat = np.outer(h_probs, a_probs)
                mat = (mat / mat.sum()) * 100

                grid_df = pd.DataFrame(
                    np.round(mat, 1),
                    index=[f"{home_team} {i}" for i in range(6)],
                    columns=[f"{away_team} {j}" for j in range(6)]
                )
                st.dataframe(grid_df.style.background_gradient(cmap="YlGnBu", axis=None).format("{:.1f}%"), use_container_width=True)

            with col_right:
                st.markdown("#### Top 5 Most Likely Scorelines")
                top_df = pd.DataFrame(top_scores).rename(columns={"score": "Scoreline", "probability_pct": "Probability (%)"})
                st.dataframe(top_df, hide_index=True, use_container_width=True)

                st.markdown("#### Classifier vs. Poisson 1X2 Comparison")
                clf_1x2 = data["classifier_1x2_pct"]
                comp_df = pd.DataFrame({
                    "Outcome": [f"{home_team} Win", "Draw", f"{away_team} Win"],
                    "Poisson Model (%)": [p_1x2["home_win"], p_1x2["draw"], p_1x2["away_win"]],
                    "ML Classifier (%)": [clf_1x2["home_win"], clf_1x2["draw"], clf_1x2["away_win"]]
                })
                st.dataframe(comp_df, hide_index=True, use_container_width=True)

with tab_elo:
    st.subheader("Current Premier League Elo Standings (Computed from Historical EOS Data)")
    elo_df = pd.DataFrame(teams_data).rename(columns={"team": "Club", "elo": "Elo Rating"})
    elo_df.index = np.arange(1, len(elo_df) + 1)
    st.dataframe(elo_df, use_container_width=True)
