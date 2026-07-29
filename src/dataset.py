"""
Dataset loader for labeled satellite tiles.

Expected folder layout (same pattern as MineTrace AI's labeling setup):

    data/
      flare_labels/
        positive/   *.tif   <- confirmed flares
        negative/   *.tif   <- no flare
      spill_labels/
        positive/   *.tif   <- confirmed spills
        negative/   *.tif   <- no spill

Each .tif should already be a cropped tile (e.g. 256x256) centered on the
region of interest. If your tiles are a different size, TARGET_SIZE in
preprocessing.py will resample them.
"""

import os
from pathlib import Path
from torch.utils.data import Dataset
import torch

from src.preprocessing import load_slstr_tile, load_sar_tile


class TileDataset(Dataset):
    def __init__(self, root_dir: str, kind: str = "flare"):
        """
        root_dir: path to flare_labels/ or spill_labels/
        kind: 'flare' (uses SLSTR loader) or 'spill' (uses SAR loader)
        """
        self.kind = kind
        self.loader_fn = load_slstr_tile if kind == "flare" else load_sar_tile

        self.samples = []
        for label, subdir in [(1, "positive"), (0, "negative")]:
            folder = Path(root_dir) / subdir
            if not folder.exists():
                raise FileNotFoundError(
                    f"Expected folder not found: {folder}. "
                    f"Create data/{kind}_labels/positive/ and .../negative/ "
                    f"and add labeled .tif tiles."
                )
            for f in folder.glob("*.tif*"):
                self.samples.append((str(f), label))

        if len(self.samples) == 0:
            raise ValueError(
                f"No labeled tiles found under {root_dir}. "
                f"Add .tif files to positive/ and negative/ subfolders."
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        filepath, label = self.samples[idx]
        tile = self.loader_fn(filepath)  # (C, H, W) normalized array
        return torch.from_numpy(tile).float(), torch.tensor([label], dtype=torch.float32)