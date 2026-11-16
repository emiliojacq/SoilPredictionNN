import numpy as np, pandas as pd
from src.config import TARGETS

def make_dummy(path="data/dummy.parquet", n=1000, n_wl=4200, seed=0):
    rng = np.random.default_rng(seed)
    wl = 400 + 0.5 * np.arange(n_wl)
    X = (0.3 + 0.1 * rng.standard_normal((n, n_wl)).cumsum(1) / 30).astype("float32")
    X = np.clip(X, 0.01, None)
    Y = np.stack([X[:, 200 + 400*k: 220 + 400*k].mean(1) * 10
                  + 0.1 * rng.standard_normal(n) for k in range(len(TARGETS))], 1)
    Y *= np.array([1, 1, 20, 100, 2, 30, 150, 25])[:len(TARGETS)]
    Y[rng.random(Y.shape) < 0.15] = np.nan

    df = pd.DataFrame(X, columns=[str(w) for w in wl])
    for j, t in enumerate(TARGETS):
        df[t] = Y[:, j]
    df["ID"] = np.arange(n)
    df["country"] = rng.choice(list("ABCDE"), n)
    df["split_random"] = rng.choice(["train", "val", "test"], n, p=[.7, .15, .15])
    df["split_country"] = np.where(df.country == "E", "test",
                                   rng.choice(["train", "val"], n, p=[.85, .15]))
    df.to_parquet(path)
    print("saved", path, df.shape)

if __name__ == "__main__":
    make_dummy()