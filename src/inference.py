"""
Loads the trained flare/spill CNNs and runs inference on preprocessed tiles.
Swap the model architecture below for whatever you actually trained
(this assumes a small CNN binary classifier, matching MineTrace AI's setup).
"""

import torch
import torch.nn as nn
import streamlit as st
import numpy as np


class DetectionCNN(nn.Module):
    """Placeholder architecture — replace with your actual trained model class."""

    def __init__(self, in_channels: int = 2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


@st.cache_resource
def load_flare_model(weights_path: str = "models/flare_cnn.pt"):
    model = DetectionCNN(in_channels=1)  # SLSTR thermal band(s)
    model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    model.eval()
    return model


@st.cache_resource
def load_spill_model(weights_path: str = "models/spill_cnn.pt"):
    model = DetectionCNN(in_channels=2)  # SAR VV + VH
    model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    model.eval()
    return model


def predict(model: nn.Module, tile: np.ndarray) -> dict:
    """Run inference on a preprocessed tile. Returns label + confidence."""
    x = torch.from_numpy(tile).unsqueeze(0).float()  # add batch dim
    with torch.no_grad():
        logit = model(x)
        prob = torch.sigmoid(logit).item()
    return {
        "detected": prob >= 0.5,
        "confidence": round(prob, 4),
    }