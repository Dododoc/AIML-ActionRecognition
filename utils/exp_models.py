"""Models for the final-project experiments. Input tensor: (batch, seq_len, n_features)."""
import os
import sys

import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from p3_train_mlp import ActionMLP  # noqa: E402  the provided baseline, unchanged


class TemporalCNN(nn.Module):
    """1D convolution over time.

    input (B, T, F) -> transpose -> (B, F, T)
    3 x [Conv1d(kernel 5 frames) -> BatchNorm -> ReLU]   the same filters slide along time, so a pattern
                                                          (e.g. 'knees bend then body leaves the floor') is
                                                          recognised wherever it happens in the window
    global average pooling over time -> (B, 64)
    Dropout 0.3 -> Linear(64 -> classes)
    """

    def __init__(self, n_feat, num_classes, width=64, kernel=5, dropout=0.3):
        super().__init__()
        layers, c = [], n_feat
        for _ in range(3):
            layers += [nn.Conv1d(c, width, kernel, padding=kernel // 2), nn.BatchNorm1d(width), nn.ReLU()]
            c = width
        self.conv = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(width, num_classes))

    def forward(self, x):
        h = self.conv(x.transpose(1, 2))        # (B, width, T)
        return self.head(h.mean(2))             # average over time


def build_model(name, seq_len, n_feat, n_classes):
    if name == "mlp":
        return ActionMLP(input_size=seq_len * n_feat, num_classes=n_classes)
    if name == "cnn":
        return TemporalCNN(n_feat, n_classes)
    raise ValueError(f"unknown model: {name}")


def n_params(model):
    return sum(p.numel() for p in model.parameters())
