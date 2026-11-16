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
    def __init__(self, n_out=len(TARGETS)):
        super().__init__()
        self.features = nn.Sequential(block(1, 32), block(32, 64), block(64, 128))
        self.pool = nn.AdaptiveAvgPool1d(1)      # average over the remaining length
        self.head = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, n_out),                # one output per target
        )

    def forward(self, x):
        x = self.features(x)                     # (B, 128, 26)
        x = self.pool(x).squeeze(-1)             # (B, 128)
        return self.head(x)                      # (B, 8)