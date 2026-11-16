import numpy as np, pandas as pd, torch
from torch.utils.data import Dataset, DataLoader
from src.config import TARGETS
from src.preprocess import preprocess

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
        self.X = torch.tensor(X).unsqueeze(1)                        # shape (N, 1, 210)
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