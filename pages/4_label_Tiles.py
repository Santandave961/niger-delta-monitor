"""
Interactive labeling tool. Browse raw, unlabeled satellite tiles one at a
time, view a rendered preview, and click Positive / Negative / Uncertain.
The file gets moved to the right folder automatically and logged to a
manifest CSV so you can audit or resume labeling later.

Folder expectations:
    data/raw_flare/*.tif        <- unlabeled candidate flare tiles
    data/raw_spill/*.tif        <- unlabeled candidate spill tiles

Labeled output:
    data/flare_labels/positive/
    data/flare_labels/negative/
    data/flare_labels/uncertain/
    data/spill_labels/positive/
    data/spill_labels/negative/
    data/spill_labels/uncertain/

Manifest log:
    data/flare_label_manifest.csv
    data/spill_label_manifest.csv
"""

import streamlit as st
import pandas as pd
import numpy as np
import rasterio
from pathlib import Path
from datetime import datetime, timezone

st.set_page_config(page_title="Label Tiles", page_icon="🏷️", layout="wide")
st.title("🏷️ Tile Labeling Tool")

kind = st.sidebar.radio("Dataset", ["flare", "spill"])
raw_dir = Path(f"data/raw_{kind}")
label_root = Path(f"data/{kind}_labels")
manifest_path = Path(f"data/{kind}_label_manifest.csv")

for sub in ["positive", "negative", "uncertain"]:
    (label_root / sub).mkdir(parents=True, exist_ok=True)
raw_dir.mkdir(parents=True, exist_ok=True)

if not manifest_path.exists():
    pd.DataFrame(columns=["filename", "label", "kind", "labeled_at"]).to_csv(manifest_path, index=False)

manifest = pd.read_csv(manifest_path)
already_labeled = set(manifest["filename"])

remaining = sorted([f for f in raw_dir.glob("*.tif*") if f.name not in already_labeled])

st.sidebar.metric("Remaining to label", len(remaining))
st.sidebar.metric("Already labeled", len(already_labeled))

if not remaining:
    st.info(
        f"No unlabeled tiles found in `{raw_dir}/`. "
        f"Add candidate `.tif` tiles there to start labeling, or switch "
        f"the dataset in the sidebar."
    )
    st.stop()

current_file = remaining[0]
st.subheader(f"Tile: {current_file.name}")
st.caption(f"{len(remaining)} tiles remaining in this batch")


@st.cache_data
def render_preview(filepath: str):
    """Render a quick-look preview image from a GeoTIFF band."""
    with rasterio.open(filepath) as src:
        band = src.read(1).astype(np.float32)
    band = np.nan_to_num(band)
    lo, hi = np.percentile(band, [2, 98])
    if hi > lo:
        band = np.clip((band - lo) / (hi - lo), 0, 1)
    else:
        band = np.zeros_like(band)
    return band


try:
    preview = render_preview(str(current_file))
    st.image(preview, caption=f"Band 1 preview — {kind}", clamp=True, use_column_width=True)
except Exception as e:
    st.error(f"Couldn't render preview: {e}")

st.divider()
col1, col2, col3 = st.columns(3)


def label_and_move(label: str):
    dest = label_root / label / current_file.name
    current_file.rename(dest)

    new_row = pd.DataFrame([{
        "filename": current_file.name,
        "label": label,
        "kind": kind,
        "labeled_at": datetime.now(timezone.utc).isoformat(),
    }])
    updated = pd.concat([manifest, new_row], ignore_index=True)
    updated.to_csv(manifest_path, index=False)
    st.rerun()


if col1.button("✅ Positive", use_container_width=True, type="primary"):
    label_and_move("positive")

if col2.button("❌ Negative", use_container_width=True):
    label_and_move("negative")

if col3.button("❓ Uncertain", use_container_width=True):
    label_and_move("uncertain")

st.divider()
with st.expander("Labeling manifest so far"):
    st.dataframe(manifest, use_container_width=True)
    if not manifest.empty:
        st.write(manifest["label"].value_counts())