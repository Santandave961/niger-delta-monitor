"""
Shared training loop for flare/spill CNN classifiers. Keeps train_flare.py
and train_spill.py thin — they just configure paths/hyperparams and call this.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from src.inference import DetectionCNN


def train_model(
    dataset,
    in_channels: int,
    output_path: str,
    epochs: int = 20,
    batch_size: int = 8,
    lr: float = 1e-3,
    val_split: float = 0.2,
    seed: int = 42,
):
    torch.manual_seed(seed)

    val_size = max(1, int(len(dataset) * val_split))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = DetectionCNN(in_channels=in_channels)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    best_val_acc = 0.0

    print(f"Training on {train_size} samples, validating on {val_size} samples")

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for x, y in train_loader:
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * x.size(0)
        train_loss /= train_size

        model.eval()
        correct = 0
        with torch.no_grad():
            for x, y in val_loader:
                logits = model(x)
                preds = (torch.sigmoid(logits) >= 0.5).float()
                correct += (preds == y).sum().item()
        val_acc = correct / val_size if val_size else 0.0

        print(f"Epoch {epoch:3d}/{epochs} | train_loss={train_loss:.4f} | val_acc={val_acc:.3f}")

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), output_path)
            print(f"  ↳ saved new best model ({val_acc:.3f}) to {output_path}")

    print(f"\nDone. Best val_acc={best_val_acc:.3f}. Weights saved to {output_path}")
    return model, best_val_acc