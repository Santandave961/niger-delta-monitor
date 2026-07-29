"""
Preprocessing utilities for Sentinel-1 SAR (oil spill) and Sentinel-3 SLSTR
(gas flare) tiles. Plug in your existing pipeline logic here — this module
just defines the interface the rest of the app expects.
"""

import numpy as np
import rasterio
from rasterio.enums import Resampling


TARGET_SIZE = (256, 256)  # match whatever your CNN was trained on


def load_sar_tile(filepath: str) -> np.ndarray:
    """Load a Sentinel-1 SAR GeoTIFF and return a normalized array (VV, VH)."""
    with rasterio.open(filepath) as src:
        arr = src.read(
            out_shape=(src.count, *TARGET_SIZE),
            resampling=Resampling.bilinear,
        ).astype(np.float32)
    return _normalize(arr)


def load_slstr_tile(filepath: str) -> np.ndarray:
    """Load a Sentinel-3 SLSTR GeoTIFF (thermal bands) and normalize."""
    with rasterio.open(filepath) as src:
        arr = src.read(
            out_shape=(src.count, *TARGET_SIZE),
            resampling=Resampling.bilinear,
        ).astype(np.float32)
    return _normalize(arr)


def _normalize(arr: np.ndarray) -> np.ndarray:
    """Per-band min-max normalization to [0, 1]. Replace with whatever
    normalization your trained model actually expects (e.g. dB scaling
    for SAR, brightness temperature scaling for SLSTR)."""
    out = np.zeros_like(arr)
    for i in range(arr.shape[0]):
        band = arr[i]
        band_min, band_max = np.nanmin(band), np.nanmax(band)
        if band_max > band_min:
            out[i] = (band - band_min) / (band_max - band_min)
    return np.nan_to_num(out)


def get_tile_bounds(filepath: str):
    """Return (west, south, east, north) bounds for map overlay placement."""
    with rasterio.open(filepath) as src:
        return src.bounds