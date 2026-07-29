"""
Cross-references model detections against NOSDRA's official incident log.
A detection "matches" a NOSDRA record if it falls within a spatial radius
and date window of a logged incident. Anything left unmatched is a
candidate "unreported" spill/flare — this is the strongest story angle
for build-in-public posts and applications.
"""

import pandas as pd
from geopy.distance import geodesic


DEFAULT_RADIUS_KM = 5.0
DEFAULT_DATE_WINDOW_DAYS = 7


def load_nosdra_records(csv_path: str = "data/nosdra_incidents.csv") -> pd.DataFrame:
    """Expected columns: incident_id, date, latitude, longitude, type, state, cause"""
    df = pd.read_csv(csv_path, parse_dates=["date"])
    return df


def match_detections(
    detections: pd.DataFrame,
    nosdra_df: pd.DataFrame,
    radius_km: float = DEFAULT_RADIUS_KM,
    date_window_days: int = DEFAULT_DATE_WINDOW_DAYS,
) -> pd.DataFrame:
    """
    detections expected columns: detection_id, date, latitude, longitude,
    type ('flare' or 'spill'), confidence

    Returns detections with an added 'nosdra_match' (bool) and
    'matched_incident_id' column.
    """
    results = []
    for _, det in detections.iterrows():
        match_id = None
        candidates = nosdra_df[
            (nosdra_df["date"] >= det["date"] - pd.Timedelta(days=date_window_days))
            & (nosdra_df["date"] <= det["date"] + pd.Timedelta(days=date_window_days))
        ]
        for _, rec in candidates.iterrows():
            dist = geodesic(
                (det["latitude"], det["longitude"]),
                (rec["latitude"], rec["longitude"]),
            ).km
            if dist <= radius_km:
                match_id = rec["incident_id"]
                break

        row = det.to_dict()
        row["nosdra_match"] = match_id is not None
        row["matched_incident_id"] = match_id
        results.append(row)

    return pd.DataFrame(results)


def summarize_matches(matched_df: pd.DataFrame) -> dict:
    total = len(matched_df)
    matched = matched_df["nosdra_match"].sum()
    return {
        "total_detections": total,
        "matched_to_nosdra": int(matched),
        "unreported_candidates": int(total - matched),
        "match_rate_pct": round(100 * matched / total, 1) if total else 0.0,
    }