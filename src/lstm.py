import torch.nn as nn
from src.config import TARGETS


class LSTMNet(nn.Module):
    """Bidirectional LSTM that reads the spectrum as a sequence, one value per step.

    Input (B, 1, L) -> output (B, 8). With the defaults it has 82,376 parameters,
    about the same as CNN1D (81,352), so the comparison is about the TYPE of model,
    not its size.
    """

    def __init__(self, n_out=len(TARGETS), hidden=48, layers=2, dropout=0.2):
        super().__init__()
        # reads the 210 steps left->right AND right->left (bidirectional),
        # 2 stacked LSTM layers, a memory of `hidden` numbers per direction
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden, num_layers=layers,
                            batch_first=True, bidirectional=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(                 # same head design as the CNN
            nn.Linear(2 * hidden, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, n_out),                  # one output per target
        )

    def forward(self, x):
        x = x.transpose(1, 2)        # (B, 1, L) -> (B, L, 1): L steps with 1 value each
        out, _ = self.lstm(x)        # (B, L, 2*hidden): memory after every step, both directions
        summary = out.mean(dim=1)    # average over all steps -> (B, 2*hidden)
        return self.head(summary)    # (B, 8)
