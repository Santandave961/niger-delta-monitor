import streamlit as st
import pandas as pd
from streamlit_folium import st_folium

from src.map_utils import build_overview_map
from src.nosdra_match import load_nosdra_records, summarize_matches

st.set_page_config(
    page_title="Niger Delta Oil Spill & Gas Flare Monitor",
    page_icon="🛰️",
    layout="wide",
)

st.title("🛰️ Niger Delta Oil Spill & Gas Flare Monitor")
st.caption(
    "Satellite-based detection pipeline (Sentinel-1 SAR + Sentinel-3 SLSTR) "
    "cross-referenced against NOSDRA incident records."
)

# --- Load demo/session detections ---
# In production, these would come from your batch inference runs, cached to
# disk/db. For now this reads from session_state so Pages 2 & 3 can populate
# it after a user runs a detection.
flares = st.session_state.get("flare_detections", pd.DataFrame())
spills = st.session_state.get("spill_detections", pd.DataFrame())

col1, col2, col3, col4 = st.columns(4)
col1.metric("Flares Detected", len(flares))
col2.metric("Spills Detected", len(spills))

all_detections = pd.concat([flares, spills], ignore_index=True) if not flares.empty or not spills.empty else pd.DataFrame()
if not all_detections.empty and "nosdra_match" in all_detections.columns:
    summary = summarize_matches(all_detections)
    col3.metric("Matched to NOSDRA", summary["matched_to_nosdra"])
    col4.metric("Unreported Candidates", summary["unreported_candidates"])
else:
    col3.metric("Matched to NOSDRA", "—")
    col4.metric("Unreported Candidates", "—")

st.divider()

with st.sidebar:
    st.header("Filters")
    states = ["All", "Bayelsa", "Rivers", "Delta", "Akwa Ibom"]
    selected_state = st.selectbox("State", states)
    date_range = st.date_input("Date range", [])
    st.info(
        "Run detections on the **Gas Flare** or **Oil Spill** pages first — "
        "results will appear here on the map."
    )

st.subheader("Detection Map")
m = build_overview_map(flares=flares, spills=spills)
st_folium(m, width=None, height=550)

st.divider()
st.subheader("About this project")
st.markdown(
    """
    This tool combines two satellite data sources to independently verify
    oil spill and gas flare activity in the Niger Delta:

    - **Sentinel-3 SLSTR** — thermal anomaly detection for active gas flares
    - **Sentinel-1 SAR** — dark-spot detection for oil spills on water surfaces

    Detections are cross-referenced against **NOSDRA** (National Oil Spill
    Detection and Response Agency) records to flag incidents that satellite
    evidence shows but official records don't — surfacing potential
    underreporting.
    """
)