import os
import numpy as np, pandas as pd, torch
from torch.utils.data import Dataset, DataLoader
from src.config import TARGETS
from src.preprocess import preprocess, resample

# ---------------------------------------------------------------------------
# DUMMY data (one parquet with everything) - unchanged, still works
# ---------------------------------------------------------------------------

def load(path, split_col):
    df = pd.read_parquet(path)
    # wavelength columns = names that are numbers like "400" or "400.5"
    wl_cols = [c for c in df.columns if c.replace(".", "", 1).isdigit()]
    X = preprocess(df[wl_cols].to_numpy(dtype="float64"))
    Y = df[TARGETS].to_numpy(dtype="float64")
    return X, Y, df[split_col].to_numpy()

class Scaler:
    # standardises each target: (y - mean) / std. Fit on TRAIN only. NaNs are ignored.
    def fit(self, Y):
        self.mean = np.nanmean(Y, 0)
        self.std = np.nanstd(Y, 0) + 1e-8
        return self
    def transform(self, Y):
        return (Y - self.mean) / self.std
    def inverse(self, Y):
        return Y * self.std + self.mean

class SpectraDS(Dataset):
    def __init__(self, X, Yn):
        self.X = torch.tensor(X).unsqueeze(1)                        # shape (N, 1, L)
        self.mask = torch.tensor(~np.isnan(Yn), dtype=torch.float32)  # 1 = value known, 0 = missing
        self.Y = torch.tensor(np.nan_to_num(Yn, nan=0.0), dtype=torch.float32)
    def __len__(self):
        return len(self.X)
    def __getitem__(self, i):
        return self.X[i], self.Y[i], self.mask[i]

def get_loaders(path, split_col="split_random", bs=64):
    X, Y, s = load(path, split_col)
    sc = Scaler().fit(Y[s == "train"])          # statistics from train rows only
    loaders = {}
    for name in ["train", "val", "test"]:
        m = s == name
        ds = SpectraDS(X[m], sc.transform(Y[m]))
        loaders[name] = DataLoader(ds, batch_size=bs, shuffle=(name == "train"))
    return loaders, sc

# ---------------------------------------------------------------------------
# REAL data (partner's files in data/)
#   X_<variant>.parquet : ID + band_1..band_N, already preprocessed AND
#                         column-standardised with train statistics -> we only
#                         average neighbouring bands, we do NOT redo SNV.
#   Y_scaled.parquet    : ID + 8 targets, already scaled (train statistics).
#   Y_scaler.csv        : mean, sd, log_transformed per target -> used to go
#                         back to ORIGINAL units.
#   split_ids.csv       : ID, split ("train" / "validation" / "test").
# ---------------------------------------------------------------------------

SPLIT_LABELS = {"train": "train", "val": "validation", "test": "test"}

def _read_x_parquet(path):
    """Read an X parquet column by column into float32 (saves memory)."""
    import pyarrow.parquet as pq
    t = pq.read_table(path)
    ids = t.column("ID").to_pandas().astype(str).to_numpy()
    bands = [n for n in t.column_names if n != "ID"]
    X = np.empty((t.num_rows, len(bands)), dtype=np.float32)
    for j, n in enumerate(bands):
        X[:, j] = t.column(n).to_numpy()
    del t
    return ids, X

def load_x(data_dir="data", variant="snv", factor=20):
    """Spectra averaged over groups of `factor` bands, cached as .npy.
    First call reads the 750 MB parquet (~1 min); later calls take ~1 s."""
    cache_dir = os.path.join(data_dir, "cache")
    cx = os.path.join(cache_dir, f"X_{variant}_r{factor}.npy")
    ci = os.path.join(cache_dir, f"X_{variant}_ids.npy")
    if os.path.exists(cx) and os.path.exists(ci):
        return np.load(ci), np.load(cx)
    ids, X = _read_x_parquet(os.path.join(data_dir, f"X_{variant}.parquet"))
    n_keep = (X.shape[1] // factor) * factor     # drop leftover bands at the end
    X = resample(X[:, :n_keep], factor).astype(np.float32)
    os.makedirs(cache_dir, exist_ok=True)
    np.save(cx, X)
    np.save(ci, ids.astype(str))
    return ids, X

class YScaler:
    """Undo partner's target scaling: y = z * sd + mean, then expm1 for log targets."""
    def __init__(self, path):
        sc = pd.read_csv(path).set_index("target").loc[TARGETS]
        self.mean = sc["mean"].to_numpy(dtype=np.float64)
        self.sd = sc["sd"].to_numpy(dtype=np.float64)
        self.is_log = sc["log_transformed"].astype(str).str.lower().eq("true").to_numpy()
    def inverse(self, Z):
        Y = np.asarray(Z, dtype=np.float64) * self.sd + self.mean
        Y[:, self.is_log] = np.expm1(Y[:, self.is_log])
        return Y

def load_real(data_dir="data", variant="snv", factor=20):
    """Returns X (N, L) float32, Z scaled targets (N, 8), split labels, ids, country."""
    ids, X = load_x(data_dir, variant, factor)
    Yd = pd.read_parquet(os.path.join(data_dir, "Y_scaled.parquet"))
    sp = pd.read_csv(os.path.join(data_dir, "split_ids.csv"), dtype={"ID": str})
    meta = pd.read_parquet(os.path.join(data_dir, "metadata.parquet"), columns=["ID", "country"])
    # join on ID: put every table in the row order of X (and fail loudly if an ID is missing)
    Yd = Yd.assign(ID=Yd["ID"].astype(str)).set_index("ID").loc[ids]
    sp = sp.set_index("ID").loc[ids]
    meta = meta.assign(ID=meta["ID"].astype(str)).set_index("ID").loc[ids]
    Z = Yd[TARGETS].to_numpy(dtype=np.float64)
    return X, Z, sp["split"].to_numpy(), ids, meta["country"].to_numpy()

def get_real_loaders(data_dir="data", variant="snv", bs=64, factor=20):
    X, Z, s, ids, country = load_real(data_dir, variant, factor)
    ysc = YScaler(os.path.join(data_dir, "Y_scaler.csv"))
    loaders = {}
    for name, label in SPLIT_LABELS.items():
        m = s == label
        assert m.sum() > 0, f"no rows with split label '{label}'"
        loaders[name] = DataLoader(SpectraDS(X[m], Z[m]), batch_size=bs, shuffle=(name == "train"))
    return loaders, ysc
