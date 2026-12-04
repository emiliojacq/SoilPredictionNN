"""Step 3 - data loading for the COUNTRY split.

Why a new loader?
    The parquet files from 07_Export_data.R were standardised with means/SDs
    computed on the RANDOM-split training rows. Those rows include samples from
    every country, so reusing those statistics would leak information about the
    held-out countries. This loader re-standardises X and Y using only the
    training COUNTRIES.

    No re-export from R is needed:
      * X: the stored values are an affine transform (x - a) / b of the
        original bands. Standardising them again with new train statistics
        gives exactly the same result as standardising the original bands.
      * Y: Y_scaler.csv holds the random-split mean/sd, so we can undo that
        scaling exactly (back to log1p space), then rescale on the train
        countries.

    X is read with src.data.load_x (same 20-band averaging and cache as the
    random-split PLSR/CNN), so results are directly comparable.

Usage:
    # PLSR / anything numpy (same return order as load_real, plus the Y scaler)
    from src.country_data import load_country
    X, Z, s, ids, country, ysc = load_country("data", "snv")
    ysc.inverse(Z_pred)   -> predictions in ORIGINAL units

    # CNN: drop-in for get_real_loaders
    from src.country_data import get_country_loaders
    loaders, ysc = get_country_loaders("data", "snv", bs=64)
"""
import os
import numpy as np
import pandas as pd
from src.config import TARGETS


# ----------------------------------------------------------------------------
# Y scaling
# ----------------------------------------------------------------------------
class SplitYScaler:
    """Standardises Y (already log1p-transformed where needed) on one set of rows.

    Same CSV format as data/Y_scaler.csv, so it can also be read by YScaler.
    """

    def __init__(self, mean, sd, log_mask, targets):
        self.mean = np.asarray(mean, float)
        self.sd = np.asarray(sd, float)
        self.log_mask = np.asarray(log_mask, bool)
        self.targets = list(targets)

    @classmethod
    def fit(cls, Yt, log_mask, targets):
        mean = np.nanmean(Yt, axis=0)
        sd = np.nanstd(Yt, axis=0, ddof=1)          # ddof=1 matches R's sd()
        sd[(sd == 0) | ~np.isfinite(sd)] = 1.0
        return cls(mean, sd, log_mask, targets)

    @classmethod
    def from_csv(cls, path, targets=TARGETS):
        df = pd.read_csv(path).set_index("target").loc[list(targets)]
        log = df["log_transformed"]
        if log.dtype != bool:                      # "TRUE"/"FALSE" strings, just in case
            log = log.astype(str).str.upper().eq("TRUE")
        return cls(df["mean"].values, df["sd"].values, log.values, targets)

    def transform(self, Yt):
        """log1p-space -> scaled space."""
        return (Yt - self.mean) / self.sd

    def inverse_scaled(self, Z):
        """scaled space -> log1p-space (the space the model is trained in, unscaled)."""
        return np.asarray(Z) * self.sd + self.mean

    def inverse(self, Z):
        """scaled space -> ORIGINAL units (undoes log1p for the skewed targets)."""
        Y = self.inverse_scaled(Z).copy()
        Y[:, self.log_mask] = np.expm1(Y[:, self.log_mask])
        return Y

    def to_csv(self, path):
        pd.DataFrame({"target": self.targets, "mean": self.mean, "sd": self.sd,
                      "log_transformed": self.log_mask}).to_csv(path, index=False)


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def load_arrays(data_dir, variant, factor=20):
    """Read X (variant, averaged over `factor` bands), Y in log1p space, IDs and
    country, all in the row order of X.

    X is returned as stored (scaled with random-split statistics); call
    standardise() with the training rows of whatever split you use.
    """
    from src.data import load_x                      # same reader + cache as load_real
    ids, X = load_x(data_dir, variant, factor)
    ids = np.asarray(ids).astype(str)
    X = np.array(X, dtype=np.float32, copy=True)     # writable (np.load may memory-map)

    Y_df = pd.read_parquet(os.path.join(data_dir, "Y_scaled.parquet"))
    meta = pd.read_parquet(os.path.join(data_dir, "metadata.parquet"), columns=["ID", "country"])
    Y_df = Y_df.assign(ID=Y_df["ID"].astype(str)).set_index("ID")
    meta = meta.assign(ID=meta["ID"].astype(str)).drop_duplicates("ID").set_index("ID")
    for name, df in [("Y_scaled.parquet", Y_df), ("metadata.parquet", meta)]:
        missing = set(ids) - set(df.index)
        if missing:
            raise ValueError(f"{len(missing)} IDs missing from {name}, e.g. {list(missing)[:5]}")
    Y_df, meta = Y_df.loc[ids], meta.loc[ids]
    country = meta["country"].astype(str).to_numpy()

    # undo the random-split scaling -> log1p space (exact, no information lost)
    old = SplitYScaler.from_csv(os.path.join(data_dir, "Y_scaler.csv"))
    Yt = old.inverse_scaled(Y_df[TARGETS].to_numpy(dtype=np.float64))
    return X, Yt, ids, country, old.log_mask


def standardise(X, Yt, train_mask, log_mask, copy=True):
    """Column-standardise X and Y with statistics from train_mask rows only."""
    if copy:
        X = X.copy()
    mu = X[train_mask].mean(axis=0, dtype=np.float64)
    sd = X[train_mask].std(axis=0, ddof=1, dtype=np.float64)
    sd[(sd == 0) | ~np.isfinite(sd)] = 1.0
    X -= mu.astype(X.dtype)
    X /= sd.astype(X.dtype)
    ysc = SplitYScaler.fit(Yt[train_mask], log_mask, TARGETS)
    return X, ysc.transform(Yt), ysc


def read_split(split_file, ids):
    sp = pd.read_csv(split_file, dtype={"ID": str}).set_index("ID")
    missing = set(ids) - set(sp.index)
    if missing:
        raise ValueError(f"{len(missing)} IDs are missing from {split_file}")
    return sp.loc[ids, "split"].to_numpy()


def load_country(data_dir="data", variant="snv", split_file=None, factor=20, save_scaler=True):
    """Drop-in replacement for load_real() for the country split.

    Returns X, Z, s, ids, country, ysc
      X       float32, standardised on the training countries
      Z       targets in scaled space (training-country statistics)
      s       'train' / 'validation' / 'test' per row
      ysc     SplitYScaler -> ysc.inverse(Z) gives original units
    """
    split_file = split_file or os.path.join(data_dir, "country_split.csv")
    X, Yt, ids, country, log_mask = load_arrays(data_dir, variant, factor)
    s = read_split(split_file, ids)
    X, Z, ysc = standardise(X, Yt, s == "train", log_mask, copy=False)
    if save_scaler:
        ysc.to_csv(os.path.join(data_dir, "Y_scaler_country.csv"))
    return X, Z, s, ids, country, ysc


def get_country_loaders(data_dir="data", variant="snv", bs=64, factor=20, split_file=None):
    """Same as src.data.get_real_loaders, but with the country split.

    Returns (loaders, ysc); ysc.inverse(Z) works exactly like YScaler.inverse.
    """
    from torch.utils.data import DataLoader
    from src.data import SpectraDS, SPLIT_LABELS
    X, Z, s, ids, country, ysc = load_country(data_dir, variant, split_file, factor)
    loaders = {}
    for name, label in SPLIT_LABELS.items():
        m = s == label
        assert m.sum() > 0, f"no rows with split label '{label}'"
        loaders[name] = DataLoader(SpectraDS(X[m], Z[m]), batch_size=bs, shuffle=(name == "train"))
    return loaders, ysc
