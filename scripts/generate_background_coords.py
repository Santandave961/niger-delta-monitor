"""
Generate random background coordinates across the Niger Delta for negative
(no-flare / no-spill) training examples. Avoids the known flare sites and
NOSDRA incident locations so negatives don't accidentally overlap positives.

Usage:
    python scripts/generate_background_coords.py --n 20 --out data/background_coords.csv

Then pull tiles for each row:
    python scripts/fetch_copernicus_tiles.py --kind spill --csv data/background_coords.csv --limit 20
    python scripts/fetch_copernicus_tiles.py --kind flare --csv data/background_coords.csv --limit 20
"""

import argparse
import random
from pathlib import Path
from datetime import datetime, timedelta

import pandas as pd

# Rough Niger Delta bounding box (covers Bayelsa, Rivers, Delta, Akwa Ibom,
# parts of Edo/Imo/Abia)
LAT_MIN, LAT_MAX = 4.2, 6.2
LON_MIN, LON_MAX = 5.2, 7.8

# Known flare/industrial sites and NOSDRA-dense zones to steer away from
# (approximate exclusion radius in degrees, ~0.05 deg ~ 5.5km)
EXCLUDE_POINTS = [
    (4.4463, 7.1698),  # Bonny
    (5.2258, 6.5975),  # Ebocha
    (5.6167, 6.4167),  # Kwale/Okpai
    (5.9333, 5.9833),  # Oben
    (5.3500, 5.3833),  # Forcados
    (5.6000, 5.1667),  # Escravos
    (5.5000, 5.9833),  # Ughelli
]
EXCLUDE_RADIUS_DEG = 0.05


def far_enough(lat: float, lon: float) -> bool:
    for elat, elon in EXCLUDE_POINTS:
        if abs(lat - elat) < EXCLUDE_RADIUS_DEG and abs(lon - elon) < EXCLUDE_RADIUS_DEG:
            return False
    return True


def random_date(start: str = "2026-01-01", end: str = "2026-07-01") -> str:
    start_dt = datetime.fromisoformat(start)
    end_dt = datetime.fromisoformat(end)
    delta_days = (end_dt - start_dt).days
    return (start_dt + timedelta(days=random.randint(0, delta_days))).strftime("%Y-%m-%d")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--out", default="data/background_coords.csv")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)

    rows = []
    attempts = 0
    while len(rows) < args.n and attempts < args.n * 20:
        attempts += 1
        lat = round(random.uniform(LAT_MIN, LAT_MAX), 4)
        lon = round(random.uniform(LON_MIN, LON_MAX), 4)
        if not far_enough(lat, lon):
            continue
        rows.append({
            "latitude": lat,
            "longitude": lon,
            "date": random_date(),
        })

    df = pd.DataFrame(rows)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} background coordinates -> {out_path}")


if __name__ == "__main__":
    main()