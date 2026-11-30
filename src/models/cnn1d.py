import torch.nn as nn
from src.config import TARGETS


def block(i, o):
    # one block: filters -> normalise -> ReLU -> halve the length
    return nn.Sequential(
        nn.Conv1d(i, o, kernel_size=7, padding=3),
        nn.BatchNorm1d(o),
        nn.ReLU(),
        nn.MaxPool1d(2),
    )


class CNN1D(nn.Module):
    """1D-CNN. Defaults (blocks=3, width=32) = the original model: 32/64/128 channels, 81,352 parameters.
    blocks=4 adds a 4th block (256 channels); width doubles/halves all channel numbers."""

    def __init__(self, n_out=len(TARGETS), blocks=3, width=32):
        super().__init__()
        chans = [width * 2 ** i for i in range(blocks)]      # e.g. 32, 64, 128 (, 256)
        layers, c_in = [], 1
        for c in chans:
            layers.append(block(c_in, c))
            c_in = c
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(1)      # average over the remaining length
        self.head = nn.Sequential(
            nn.Linear(c_in, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, n_out),                # one output per target
        )

    def forward(self, x):
        x = self.features(x)                     # (B, channels, L / 2**blocks)
        x = self.pool(x).squeeze(-1)             # (B, channels)
        return self.head(x)                      # (B, 8)
