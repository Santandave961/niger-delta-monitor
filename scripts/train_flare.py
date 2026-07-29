"""
Train the gas flare detection CNN on labeled Sentinel-3 SLSTR tiles.

Usage:
    python scripts/train_flare.py
    python scripts/train_flare.py --epochs 30 --lr 0.0005

Expects labeled tiles at:
    data/flare_labels/positive/*.tif
    data/flare_labels/negative/*.tif
"""

import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.dataset import TileDataset
from src.train_utils import train_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/flare_labels")
    parser.add_argument("--output", default="models/flare_cnn.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    dataset = TileDataset(args.data_dir, kind="flare")

    train_model(
        dataset=dataset,
        in_channels=1,  # SLSTR thermal band(s) — adjust if you use more bands
        output_path=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )


if __name__ == "__main__":
    main()