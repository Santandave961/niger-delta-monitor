"""
Train the oil spill detection CNN on labeled Sentinel-1 SAR tiles.

Usage:
    python scripts/train_spill.py
    python scripts/train_spill.py --epochs 30 --lr 0.0005

Expects labeled tiles at:
    data/spill_labels/positive/*.tif
    data/spill_labels/negative/*.tif
"""

import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.dataset import TileDataset
from src.train_utils import train_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/spill_labels")
    parser.add_argument("--output", default="models/spill_cnn.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    dataset = TileDataset(args.data_dir, kind="spill")

    train_model(
        dataset=dataset,
        in_channels=2,  # SAR VV + VH
        output_path=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )


if __name__ == "__main__":
    main()