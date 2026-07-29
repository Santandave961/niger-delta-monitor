import streamlit as st
import pandas as pd

from src.nosdra_match import load_nosdra_records, match_detections, summarize_matches

st.set_page_config(page_title="NOSDRA Cross-Reference", page_icon="📋", layout="wide")
st.title("📋 NOSDRA Cross-Reference")

st.markdown(
    "Compares your model's detections against NOSDRA's official incident log. "
    "Unmatched detections are candidate **unreported** incidents — this is the "
    "headline finding for build-in-public posts and applications."
)

flares = st.session_state.get("flare_detections", pd.DataFrame())
spills = st.session_state.get("spill_detections", pd.DataFrame())
all_detections = pd.concat([flares, spills], ignore_index=True)

if all_detections.empty:
    st.info("Run detections on the Gas Flare and Oil Spill pages first.")
    st.stop()

try:
    nosdra_df = load_nosdra_records()
except FileNotFoundError:
    st.warning(
        "No NOSDRA records found at data/nosdra_incidents.csv. "
        "Upload the CSV below or add it to the data/ folder."
    )
    uploaded_csv = st.file_uploader("NOSDRA incident CSV", type=["csv"])
    if uploaded_csv is None:
        st.stop()
    nosdra_df = pd.read_csv(uploaded_csv, parse_dates=["date"])

col1, col2 = st.columns(2)
radius_km = col1.slider("Match radius (km)", 1, 20, 5)
date_window = col2.slider("Date window (± days)", 1, 30, 7)

with st.spinner("Cross-referencing..."):
    matched = match_detections(all_detections, nosdra_df, radius_km, date_window)

summary = summarize_matches(matched)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Detections", summary["total_detections"])
c2.metric("Matched to NOSDRA", summary["matched_to_nosdra"])
c3.metric("Unreported Candidates", summary["unreported_candidates"])
c4.metric("Match Rate", f"{summary['match_rate_pct']}%")

st.divider()

tab1, tab2 = st.tabs(["⚠️ Unreported Candidates", "✅ Matched Detections"])
with tab1:
    unmatched = matched[~matched["nosdra_match"]]
    st.dataframe(unmatched, use_container_width=True)
with tab2:
    matched_only = matched[matched["nosdra_match"]]
    st.dataframe(matched_only, use_container_width=True)