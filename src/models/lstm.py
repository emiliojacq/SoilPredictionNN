import torch.nn as nn
from src.config import TARGETS


class LSTMNet(nn.Module):
    """Bidirectional LSTM that reads the spectrum as a sequence.

    Defaults (chunk=1, frontend="none") = the original model: one value per step,
    210 steps, 82,376 parameters.
    chunk=10       : each step gets 10 neighbouring values -> 21 steps (shorter memory path).
    frontend="conv": two small conv blocks first (1->16->32 channels, length /4),
                     then the LSTM reads 52 steps of 32 features (CNN-LSTM).
    """

    def __init__(self, n_out=len(TARGETS), hidden=48, layers=2, dropout=0.2, chunk=1, frontend="none"):
        super().__init__()
        self.chunk, self.frontend = chunk, frontend
        if frontend == "conv":
            self.front = nn.Sequential(
                nn.Conv1d(1, 16, kernel_size=7, padding=3), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2),
                nn.Conv1d(16, 32, kernel_size=7, padding=3), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            )
            in_size = 32
        else:
            in_size = chunk
        self.lstm = nn.LSTM(input_size=in_size, hidden_size=hidden, num_layers=layers,
                            batch_first=True, bidirectional=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(                 # same head design as the CNN
            nn.Linear(2 * hidden, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, n_out),
        )

    def forward(self, x):                          # x: (B, 1, L)
        if self.frontend == "conv":
            x = self.front(x).transpose(1, 2)      # (B, 32, L/4) -> (B, L/4 steps, 32 features)
        else:
            B, _, L = x.shape
            L2 = (L // self.chunk) * self.chunk    # drop leftover values at the end
            x = x[:, 0, :L2].reshape(B, L2 // self.chunk, self.chunk)   # (B, steps, chunk)
        out, _ = self.lstm(x)                      # (B, steps, 2*hidden)
        return self.head(out.mean(dim=1))          # average over steps -> (B, 8)
