import requests
import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import poisson

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="MatchIQ — EPL Predictor", page_icon="⚽", layout="wide")
st.title("MatchIQ — Premier League Match & Scoreline Predictor")


@st.cache_data(ttl=30)
def fetch_teams():
    res = requests.get(f"{API_URL}/teams", timeout=5)
    res.raise_for_status()
    return res.json()


try:
    meta = fetch_teams()
    teams_data = meta["teams"]
    latest_date = meta["latest_data_date"]
    team_names = [t["team"] for t in teams_data]
except Exception as e:
    st.error(f"Cannot reach MatchIQ API at {API_URL}. Start it first with: `uvicorn api.main:app --reload`\n\nError: {e}")
    st.stop()

st.caption(f"Powered by FastAPI, Season-Adjusted Elo & Dual Poisson xG | Latest Match in CSV: **{latest_date}**")

# Sidebar Controls
st.sidebar.header("Fixture Setup")
default_home = team_names.index("Man United") if "Man United" in team_names else 0
default_away = team_names.index("Crystal Palace") if "Crystal Palace" in team_names else 1

home_team = st.sidebar.selectbox("Home Team", team_names, index=default_home)
away_team = st.sidebar.selectbox("Away Team", team_names, index=default_away)

st.sidebar.divider()
use_odds = st.sidebar.toggle("Include Bookmaker Market Odds", value=False, help="Keep OFF to predict purely from recent team form & Elo.")
home_odds = st.sidebar.number_input("Home Win Odds", min_value=1.01, value=2.40, step=0.05, disabled=not use_odds)
draw_odds = st.sidebar.number_input("Draw Odds", min_value=1.01, value=3.40, step=0.05, disabled=not use_odds)
away_odds = st.sidebar.number_input("Away Win Odds", min_value=1.01, value=2.90, step=0.05, disabled=not use_odds)

tab_pred, tab_elo = st.tabs(["Match Forecast & Form Audit", "Live Team Elo Rankings"])

with tab_pred:
    if home_team == away_team:
        st.warning("Select two different teams in the sidebar to run a prediction.")
    else:
        payload = {
            "home_team": home_team,
            "away_team": away_team,
            "use_odds": use_odds,
            "home_odds": home_odds,
            "draw_odds": draw_odds,
            "away_odds": away_odds
        }
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=5)
        data = response.json()

        elo = data["elo_ratings"]
        p_1x2 = data["poisson_forecast"]["poisson_1x2_pct"]
        xg = data["poisson_forecast"]["expected_goals"]
        goals_mkt = data["poisson_forecast"]["goals_market_pct"]
        top_scores = data["poisson_forecast"]["top_5_exact_scores"]
        form_h = data["recent_form_audit"]["home"]
        form_a = data["recent_form_audit"]["away"]

        st.subheader(f"{home_team} (Elo {elo['home_elo']})  vs  {away_team} (Elo {elo['away_elo']})")
        st.caption(f"Prediction Engine Mode: **{data['mode']}**")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric(f"{home_team} Win", f"{p_1x2['home_win']}%", f"xG: {xg['home_xg']}")
        c2.metric("Draw", f"{p_1x2['draw']}%")
        c3.metric(f"{away_team} Win", f"{p_1x2['away_win']}%", f"xG: {xg['away_xg']}")
        c4.metric("Over 2.5 Goals", f"{goals_mkt['over_2_5']}%", f"Under 2.5: {goals_mkt['under_2_5']}%")

        # Recent Form Audit Table
        st.markdown("#### Recent Form Audit (What the Model Sees from Your CSVs)")
        audit_df = pd.DataFrame([
            {
                "Club": form_h["team"],
                "Last 5 Results": form_h["last_5_form"],
                "Last 5 Pts (of 15)": form_h["last_5_points"],
                "Goals Scored (L5)": form_h["last_5_gf"],
                "Goals Conceded (L5)": form_h["last_5_ga"],
                "Last Match Date": form_h["last_match_date"],
                "Last Opponent": form_h["last_opponent"]
            },
            {
                "Club": form_a["team"],
                "Last 5 Results": form_a["last_5_form"],
                "Last 5 Pts (of 15)": form_a["last_5_points"],
                "Goals Scored (L5)": form_a["last_5_gf"],
                "Goals Conceded (L5)": form_a["last_5_ga"],
                "Last Match Date": form_a["last_match_date"],
                "Last Opponent": form_a["last_opponent"]
            }
        ])
        st.dataframe(audit_df, hide_index=True, use_container_width=True)

        st.divider()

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

with tab_elo:
    st.subheader(f"Season-Adjusted Elo Standings (As of {latest_date})")
    elo_df = pd.DataFrame(teams_data).rename(columns={"team": "Club", "elo": "Elo Rating"})
    elo_df.index = np.arange(1, len(elo_df) + 1)
    st.dataframe(elo_df, use_container_width=True)
