import io
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Match Outcome + MVP Predictor", layout="wide")
st.title("🎮 Match Outcome + MVP Prediction")

# ----------------------------
# Feature columns (must match training)
# ----------------------------
MATCH_FEATURE_COLS = [
    "duration",
    "tower_status_radiant",
    "tower_status_dire",
    "barracks_status_radiant",
    "barracks_status_dire",
    "first_blood_time",
    "game_mode",
    "negative_votes",
    "positive_votes",
    "cluster",
]

MVP_FEATURE_COLS = [
    "kills",
    "deaths",
    "assists",
    "gold",
    "gold_spent",
    "gold_per_min",
    "xp_per_min",
    "last_hits",
    "denies",
    "hero_damage",
    "hero_healing",
    "tower_damage",
    "level",
]

# ----------------------------
# Load models
# ----------------------------
@st.cache_resource
def load_models():
    match_model = joblib.load("match_random_forest.joblib")
    mvp_model = joblib.load("mvp_logreg.joblib")
    return match_model, mvp_model

try:
    match_model, mvp_model = load_models()
except Exception as e:
    st.error("❌ I couldn't load your model files.")
    st.write("Make sure these files are in the SAME folder/repo as app.py:")
    st.code("match_random_forest.joblib\nmvp_logreg.joblib")
    st.write("Error details:")
    st.code(str(e))
    st.stop()

tabs = st.tabs(["🏆 Match Outcome (radiant_win)", "⭐ MVP Prediction"])

# ============================================================
# TAB 1: MATCH OUTCOME
# ============================================================
with tabs[0]:
    st.subheader("🏆 Predict Match Outcome (radiant_win)")
    st.caption("Model file: match_random_forest.joblib")

    mode = st.radio("Choose input method", ["Manual input", "Upload CSV"], horizontal=True, key="match_mode")

    if mode == "Manual input":
        st.write("Enter match features:")
        cols = st.columns(3)
        vals = {}

        for i, c in enumerate(MATCH_FEATURE_COLS):
            with cols[i % 3]:
                vals[c] = st.number_input(c, value=0.0)

        if st.button("Predict match outcome", type="primary"):
            X = pd.DataFrame([vals], columns=MATCH_FEATURE_COLS)
            pred = match_model.predict(X)[0]

            st.success(f"Prediction: **{'Radiant Win (1)' if int(pred)==1 else 'Radiant Lose (0)'}**")

            if hasattr(match_model, "predict_proba"):
                proba = match_model.predict_proba(X)[0]
                st.write("Probabilities:")
                st.write({"Lose (0)": float(proba[0]), "Win (1)": float(proba[1])})

    else:
        file = st.file_uploader("Upload a CSV with the match feature columns", type=["csv"], key="match_csv")
        if file:
            df = pd.read_csv(file)
            st.write("Preview:")
            st.dataframe(df.head(30), use_container_width=True)

            missing = [c for c in MATCH_FEATURE_COLS if c not in df.columns]
            if missing:
                st.error(f"Missing columns: {missing}")
                st.stop()

            if st.button("Predict for all rows", type="primary"):
                X = df[MATCH_FEATURE_COLS].copy()
                preds = match_model.predict(X)

                out = df.copy()
                out["pred_radiant_win"] = preds

                if hasattr(match_model, "predict_proba"):
                    p = match_model.predict_proba(X)
                    out["proba_lose_0"] = p[:, 0]
                    out["proba_win_1"] = p[:, 1]

                st.success("Done!")
                st.dataframe(out.head(50), use_container_width=True)

                st.download_button(
                    "Download match predictions CSV",
                    data=out.to_csv(index=False).encode("utf-8"),
                    file_name="match_predictions.csv",
                    mime="text/csv",
                )

# ============================================================
# TAB 2: MVP PREDICTION
# ============================================================
with tabs[1]:
    st.subheader("⭐ MVP Prediction")
    st.caption("Model file: mvp_logreg.joblib")

    mode = st.radio(
        "Choose input method",
        ["Manual single player", "Upload players CSV (choose MVP per match_id)"],
        horizontal=True,
        key="mvp_mode",
    )

    if mode == "Manual single player":
        st.write("Enter player features:")
        cols = st.columns(3)
        vals = {}

        for i, c in enumerate(MVP_FEATURE_COLS):
            with cols[i % 3]:
                vals[c] = st.number_input(c, value=0.0, key=f"mvp_{c}")

        if st.button("Predict MVP", type="primary"):
            X = pd.DataFrame([vals], columns=MVP_FEATURE_COLS)
            pred = mvp_model.predict(X)[0]

            st.success(f"Prediction: **{'MVP (1)' if int(pred)==1 else 'Non-MVP (0)'}**")

            if hasattr(mvp_model, "predict_proba"):
                proba = mvp_model.predict_proba(X)[0]
                st.write("Probabilities:")
                st.write({"Non-MVP (0)": float(proba[0]), "MVP (1)": float(proba[1])})

    else:
        file = st.file_uploader(
            "Upload players CSV (must include match_id + MVP features)",
            type=["csv"],
            key="players_csv",
        )
        if file:
            df = pd.read_csv(file)
            st.write("Preview:")
            st.dataframe(df.head(30), use_container_width=True)

            required = ["match_id"] + MVP_FEATURE_COLS
            missing = [c for c in required if c not in df.columns]
            if missing:
                st.error(f"Missing columns: {missing}")
                st.stop()

            if st.button("Predict MVP for each match", type="primary"):
                X = df[MVP_FEATURE_COLS].copy()

                out = df.copy()
                out["pred_is_mvp"] = mvp_model.predict(X)

                # Use probability to pick MVP per match (better than hard 0/1)
                if hasattr(mvp_model, "predict_proba"):
                    p = mvp_model.predict_proba(X)
                    out["proba_mvp_1"] = p[:, 1]
                else:
                    out["proba_mvp_1"] = out["pred_is_mvp"].astype(float)

                # Choose top player per match_id
                idx = out.groupby("match_id")["proba_mvp_1"].idxmax()
                out["chosen_mvp_for_match"] = 0
                out.loc[idx, "chosen_mvp_for_match"] = 1

                st.success("Done! (chosen_mvp_for_match=1 is the selected MVP)")
                st.dataframe(out.head(50), use_container_width=True)

                st.download_button(
                    "Download MVP predictions CSV",
                    data=out.to_csv(index=False).encode("utf-8"),
                    file_name="mvp_predictions.csv",
                    mime="text/csv",
                )
