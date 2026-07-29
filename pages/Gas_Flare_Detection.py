import streamlit as st
import pandas as pd
from datetime import date

from src.preprocessing import load_slstr_tile, get_tile_bounds
from src.inference import load_flare_model, predict

st.set_page_config(page_title="Gas Flare Detection", page_icon="🔥", layout="wide")
st.title("🔥 Gas Flare Detection — Sentinel-3 SLSTR")

st.markdown(
    "Upload a Sentinel-3 SLSTR GeoTIFF tile (thermal band) to run flare detection."
)

uploaded = st.file_uploader("SLSTR tile (.tif / .tiff)", type=["tif", "tiff"])
det_date = st.date_input("Acquisition date", value=date.today())
lat = st.number_input("Tile center latitude", value=4.85, format="%.5f")
lon = st.number_input("Tile center longitude", value=6.5, format="%.5f")

if uploaded is not None:
    tmp_path = f"/tmp/{uploaded.name}"
    with open(tmp_path, "wb") as f:
        f.write(uploaded.getbuffer())

    with st.spinner("Preprocessing tile..."):
        tile = load_slstr_tile(tmp_path)

    with st.spinner("Running flare detection model..."):
        model = load_flare_model()
        result = predict(model, tile)

    st.subheader("Result")
    if result["detected"]:
        st.error(f"🔥 Flare detected — confidence {result['confidence']:.1%}")
    else:
        st.success(f"No flare detected — confidence {1 - result['confidence']:.1%}")

    st.image(tile[0], caption="Thermal band (normalized)", clamp=True, use_column_width=True)

    if st.button("Add to session detections"):
        new_row = pd.DataFrame([{
            "detection_id": f"flare_{len(st.session_state.get('flare_detections', pd.DataFrame()))+1}",
            "date": pd.Timestamp(det_date),
            "latitude": lat,
            "longitude": lon,
            "type": "flare",
            "confidence": result["confidence"],
        }])
        existing = st.session_state.get("flare_detections", pd.DataFrame())
        st.session_state["flare_detections"] = pd.concat([existing, new_row], ignore_index=True)
        st.success("Added — check the Home page map.")
else:
    st.info("Upload a tile to begin, or wire this up to a batch job pulling from Copernicus Data Space.")