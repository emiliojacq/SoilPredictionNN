import os
import numpy as np
from src.data import load_real, YScaler


def train_range(data_dir="data", variant="snv"):
    """Min and max of every target over the TRAIN rows, in original units."""
    X, Z, s, ids, country = load_real(data_dir, variant)
    Ytr = YScaler(os.path.join(data_dir, "Y_scaler.csv")).inverse(Z[s == "train"])
    return np.nanmin(Ytr, 0), np.nanmax(Ytr, 0)


def clip_to_train(P, lo, hi):
    """Clip predictions (original units) to the training range of each target.
    Uses only training information, so no leakage. Returns clipped P and the
    number of clipped predictions per target."""
    n_clipped = ((P < lo) | (P > hi)).sum(0)
    return np.clip(P, lo, hi), n_clipped
