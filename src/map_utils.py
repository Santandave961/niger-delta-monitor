"""
Builds folium maps with flare/spill detection overlays for the Streamlit app.
"""

import folium
from folium.plugins import MarkerCluster
import pandas as pd

NIGER_DELTA_CENTER = (4.85, 6.5)  # roughly centered over Bayelsa/Rivers/Delta
DEFAULT_ZOOM = 8


def build_overview_map(
    flares: pd.DataFrame = None,
    spills: pd.DataFrame = None,
) -> folium.Map:
    m = folium.Map(location=NIGER_DELTA_CENTER, zoom_start=DEFAULT_ZOOM, tiles="cartodbpositron")

    if flares is not None and not flares.empty:
        flare_layer = folium.FeatureGroup(name="🔥 Gas Flares")
        cluster = MarkerCluster().add_to(flare_layer)
        for _, row in flares.iterrows():
            color = "green" if row.get("nosdra_match") else "orange"
            folium.CircleMarker(
                location=(row["latitude"], row["longitude"]),
                radius=6,
                color=color,
                fill=True,
                fill_opacity=0.8,
                popup=_flare_popup(row),
            ).add_to(cluster)
        flare_layer.add_to(m)

    if spills is not None and not spills.empty:
        spill_layer = folium.FeatureGroup(name="🛢️ Oil Spills")
        cluster = MarkerCluster().add_to(spill_layer)
        for _, row in spills.iterrows():
            color = "green" if row.get("nosdra_match") else "red"
            folium.CircleMarker(
                location=(row["latitude"], row["longitude"]),
                radius=6,
                color=color,
                fill=True,
                fill_opacity=0.8,
                popup=_spill_popup(row),
            ).add_to(cluster)
        spill_layer.add_to(m)

    folium.LayerControl().add_to(m)
    return m


def _flare_popup(row) -> str:
    status = "✅ Matched to NOSDRA" if row.get("nosdra_match") else "⚠️ Unreported"
    return f"""
    <b>Gas Flare Detection</b><br>
    Date: {row.get('date')}<br>
    Confidence: {row.get('confidence')}<br>
    {status}
    """


def _spill_popup(row) -> str:
    status = "✅ Matched to NOSDRA" if row.get("nosdra_match") else "⚠️ Unreported"
    return f"""
    <b>Oil Spill Detection</b><br>
    Date: {row.get('date')}<br>
    Confidence: {row.get('confidence')}<br>
    {status}
    """