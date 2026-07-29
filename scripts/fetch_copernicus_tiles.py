"""
Pull ready-to-use, georeferenced GeoTIFF tiles from the Copernicus Data
Space Ecosystem's Sentinel Hub Process API — for Sentinel-3 SLSTR
(gas flare thermal) or Sentinel-1 (oil spill SAR) — centered on given
coordinates and dates, e.g. rows from your nosdra_incidents.csv.

Why this instead of raw product downloads:
Raw Sentinel-3 SLSTR L1B data is swath geometry, not a flat grid — it needs
separate geolocation files to place pixels on a map, and ships as NetCDF
inside a multi-GB .SEN3 archive. The Process API sidesteps all of that: you
give it a bounding box + evalscript, it returns a small, already-georeferenced
GeoTIFF. Much more reliable for building a labeled tile dataset.

SETUP
-----
1. Create a free account at https://dataspace.copernicus.eu
2. Generate an OAuth client at:
   https://shapps.dataspace.copernicus.eu/dashboard/#/account/settings
   (this gives you a Client ID and Client Secret — different from your
   login username/password)
3. Set them as environment variables:

   Windows (PowerShell):
     $env:SH_CLIENT_ID="your-client-id"
     $env:SH_CLIENT_SECRET="your-client-secret"

   Mac/Linux:
     export SH_CLIENT_ID="your-client-id"
     export SH_CLIENT_SECRET="your-client-secret"

4. Install the Sentinel Hub Python package:
     pip install sentinelhub

USAGE
-----
    python scripts/fetch_copernicus_tiles.py --kind spill --csv data/nosdra_incidents.csv --limit 20
    python scripts/fetch_copernicus_tiles.py --kind flare --lat 4.85 --lon 6.5 --date 2026-06-20

Output tiles land in data/raw_spill/ or data/raw_flare/, ready for the
🏷️ Label Tiles page.
"""

import argparse
import os
import sys
import time
from pathlib import Path
from datetime import datetime, timedelta

import pandas as pd

from sentinelhub import (
    SHConfig,
    BBox,
    CRS,
    bbox_to_dimensions,
    SentinelHubRequest,
    DataCollection,
    MimeType,
)

TILE_KM = 2.56  # tile width/height in km (~256px at 10m resolution)
TILE_PX = 256

# Sentinel-3 SLSTR band S8 = thermal IR brightness temperature (fire/flare sensitive)
FLARE_EVALSCRIPT = """
//VERSION=3
function setup() {
  return {
    input: [{ bands: ["S8"], units: "BRIGHTNESS_TEMPERATURE" }],
    output: { bands: 1, sampleType: "FLOAT32" }
  };
}
function evaluatePixel(sample) {
  return [sample.S8];
}
"""

# Sentinel-1 VV + VH backscatter, linear power units (for spill dark-spot detection)
SPILL_EVALSCRIPT = """
//VERSION=3
function setup() {
  return {
    input: [{ bands: ["VV", "VH"] }],
    output: { bands: 2, sampleType: "FLOAT32" }
  };
}
function evaluatePixel(sample) {
  return [sample.VV, sample.VH];
}
"""


def get_config() -> SHConfig:
    client_id = os.getenv("SH_CLIENT_ID")
    client_secret = os.getenv("SH_CLIENT_SECRET")
    if not client_id or not client_secret:
        print("Set SH_CLIENT_ID and SH_CLIENT_SECRET environment variables first.")
        print("Generate them at: https://shapps.dataspace.copernicus.eu/dashboard/#/account/settings")
        sys.exit(1)

    config = SHConfig()
    config.sh_client_id = client_id
    config.sh_client_secret = client_secret
    config.sh_base_url = "https://sh.dataspace.copernicus.eu"
    config.sh_token_url = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
    return config


def make_bbox(lat: float, lon: float, km: float = TILE_KM) -> BBox:
    # Fixed degrees-per-km buffer, accurate enough at Niger Delta latitudes (~4-6°N)
    buffer_deg = km / 111.0 / 2
    return BBox(
        bbox=[lon - buffer_deg, lat - buffer_deg, lon + buffer_deg, lat + buffer_deg],
        crs=CRS.WGS84,
    )


def fetch_tile(config: SHConfig, kind: str, lat: float, lon: float, date: str,
               window_days: int, out_dir: Path, collection) -> bool:
    center = datetime.fromisoformat(date)
    start = (center - timedelta(days=window_days)).strftime("%Y-%m-%d")
    end = (center + timedelta(days=window_days)).strftime("%Y-%m-%d")

    bbox = make_bbox(lat, lon)
    size = bbox_to_dimensions(bbox, resolution=TILE_KM * 1000 / TILE_PX)

    if kind == "flare":
        evalscript = FLARE_EVALSCRIPT
    else:
        evalscript = SPILL_EVALSCRIPT

    request = SentinelHubRequest(
        evalscript=evalscript,
        input_data=[
            SentinelHubRequest.input_data(
                data_collection=collection,
                time_interval=(start, end),
                mosaicking_order="mostRecent",
            )
        ],
        responses=[SentinelHubRequest.output_response("default", MimeType.TIFF)],
        bbox=bbox,
        size=size,
        config=config,
    )

    print(f"Requesting {kind} tile for ({lat}, {lon}) around {date} (window {start}..{end})...")
    try:
        data = request.get_data()
    except Exception as e:
        print(f"  request failed: {e}")
        return False

    if not data or data[0] is None:
        print("  no data returned — try a wider --window-days")
        return False

    import numpy as np
    arr = data[0]
    if isinstance(arr, np.ndarray) and (arr == 0).all():
        print("  returned tile is all zeros — likely no coverage for this window")
        return False

    out_dir.mkdir(parents=True, exist_ok=True)
    tile_name = f"{kind}_{date}_{lat:.4f}_{lon:.4f}.tif"
    out_path = out_dir / tile_name

    import rasterio
    from rasterio.transform import from_bounds

    transform = from_bounds(*bbox, width=size[0], height=size[1])
    count = arr.shape[-1] if arr.ndim == 3 else 1
    arr_write = arr.transpose(2, 0, 1) if arr.ndim == 3 else arr[None, ...]

    with rasterio.open(
        out_path, "w",
        driver="GTiff",
        height=size[1], width=size[0],
        count=count, dtype="float32",
        crs="EPSG:4326", transform=transform,
    ) as dst:
        dst.write(arr_write.astype("float32"))

    print(f"  saved: {out_path}")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=["flare", "spill"], required=True)
    parser.add_argument("--csv", help="CSV with latitude, longitude, date columns")
    parser.add_argument("--lat", type=float)
    parser.add_argument("--lon", type=float)
    parser.add_argument("--date", help="YYYY-MM-DD")
    parser.add_argument("--window-days", type=int, default=5)
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()

    config = get_config()
    out_dir = Path(f"data/raw_{args.kind}")

    if args.kind == "flare":
        collection = DataCollection.SENTINEL3_SLSTR.define_from(
            "s3slstr_cdse", service_url=config.sh_base_url
        )
    else:
        collection = DataCollection.SENTINEL1_IW.define_from(
            "s1iw_cdse", service_url=config.sh_base_url
        )

    if args.csv:
        df = pd.read_csv(args.csv, parse_dates=["date"]).head(args.limit)
        successes = 0
        for _, row in df.iterrows():
            ok = fetch_tile(
                config, args.kind,
                lat=row["latitude"], lon=row["longitude"],
                date=row["date"].strftime("%Y-%m-%d"),
                window_days=args.window_days, out_dir=out_dir,
                collection=collection,
            )
            successes += int(ok)
            time.sleep(1)
        print(f"\nDone: {successes}/{len(df)} tiles saved to {out_dir}/")
    elif args.lat is not None and args.lon is not None and args.date:
        fetch_tile(config, args.kind, args.lat, args.lon, args.date,
                    args.window_days, out_dir, collection=collection)
    else:
        print("Provide either --csv, or --lat/--lon/--date for a single pull.")
        sys.exit(1)


if __name__ == "__main__":
    main()