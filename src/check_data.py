"""src/check_data.py - verify how partner's files were scaled (leakage checks).

Usage (from soil-spectra folder, PyTorch module loaded):
    python src/check_data.py data
Writes check_out.txt. Loads one X file at a time (~1.2 GB peak memory).
"""
import os
import sys

import numpy as np
import pandas as pd

TARGETS = ["pH.in.CaCl2", "pH.in.H2O", "OC", "CaCO3", "N", "P", "K", "CEC"]
OUT = None


def p(*args):
    s = " ".join(str(a) for a in args)
    print(s, flush=True)
    if OUT is not None:
        OUT.write(s + "\n")
        OUT.flush()


def invert_y(Z, scaler):
    """Scaled targets (n, 8) in TARGETS order -> original units.
    z * sd + mean, then expm1 for log-transformed targets (log1p hypothesis)."""
    sc = scaler.set_index("target").loc[TARGETS]
    raw = Z * sc["sd"].to_numpy() + sc["mean"].to_numpy()
    is_log = sc["log_transformed"].astype(str).str.lower().eq("true").to_numpy()
    raw[:, is_log] = np.expm1(raw[:, is_log])
    return raw, is_log


def check_y_scaling(Z, train):
    t = pd.DataFrame({
        "all_mean": Z.mean(0), "all_std": Z.std(0, ddof=1),
        "train_mean": Z[train].mean(0), "train_std": Z[train].std(0, ddof=1),
    }, index=TARGETS)
    p(t.round(6).to_string())
    dev_all = max(np.abs(t.all_mean).max(), np.abs(t.all_std - 1).max())
    dev_tr = max(np.abs(t.train_mean).max(), np.abs(t.train_std - 1).max())
    p(f"  largest deviation from mean 0 / std 1:  ALL rows {dev_all:.2e}   TRAIN rows {dev_tr:.2e}")
    if dev_tr < 1e-6:
        p("  VERDICT: Y scaler fitted on TRAIN rows only -> no leakage")
    elif dev_all < 1e-6:
        p("  VERDICT: Y scaler fitted on ALL rows -> mild leakage (val/test statistics used)")
    else:
        p("  VERDICT: neither exactly 0/1 -> fitted on some other subset; ask partner")
    return dev_tr, dev_all


def check_y_original(raw, is_log):
    rows = []
    for j, t in enumerate(TARGETS):
        v = raw[:, j]
        vals, counts = np.unique(np.round(v, 6), return_counts=True)
        k = counts.argmax()
        rows.append([t, bool(is_log[j]), v.min(), np.percentile(v, 1), np.median(v),
                     np.percentile(v, 99), v.max(), int((v < -1e-6).sum()), vals[k], counts[k]])
    df = pd.DataFrame(rows, columns=["target", "log", "min", "p1", "median", "p99", "max",
                                     "n_negative", "most_common", "n_most_common"]).set_index("target")
    p(df.round(3).to_string())


def load_x(path):
    import pyarrow.parquet as pq
    t = pq.read_table(path)
    ids = t.column("ID").to_pandas().astype(str).to_numpy()
    names = [n for n in t.column_names if n != "ID"]
    X = np.empty((t.num_rows, len(names)), dtype=np.float32)
    for j, n in enumerate(names):
        X[:, j] = t.column(n).to_numpy()
    del t
    return ids, names, X


def check_x(X, train):
    cm_all = X.mean(0, dtype=np.float64)
    cs_all = X.std(0, ddof=1, dtype=np.float64)
    Xt = X[train]
    cm_tr = Xt.mean(0, dtype=np.float64)
    cs_tr = Xt.std(0, ddof=1, dtype=np.float64)
    del Xt
    dev_all = max(np.abs(cm_all).max(), np.abs(cs_all - 1).max())
    dev_tr = max(np.abs(cm_tr).max(), np.abs(cs_tr - 1).max())
    p(f"  per-WAVELENGTH, ALL rows:   |mean| max {np.abs(cm_all).max():.2e}, std range {cs_all.min():.4f}..{cs_all.max():.4f}")
    p(f"  per-WAVELENGTH, TRAIN rows: |mean| max {np.abs(cm_tr).max():.2e}, std range {cs_tr.min():.4f}..{cs_tr.max():.4f}")
    # float32 storage limits precision, so 'exact' means < 1e-4 here
    if dev_tr < 1e-4:
        p("  VERDICT: columns standardised with TRAIN statistics -> no leakage")
    elif dev_all < 1e-4:
        p("  VERDICT: columns standardised with ALL-row statistics -> mild leakage")
    else:
        p("  VERDICT: columns NOT exactly standardised on all or train rows")
    rm = X.mean(1, dtype=np.float64)
    rs = X.std(1, ddof=1, dtype=np.float64)
    p(f"  per-SPECTRUM mean: min {rm.min():.4f}, median {np.median(rm):.4f}, max {rm.max():.4f}")
    p(f"  per-SPECTRUM std:  min {rs.min():.4f}, median {np.median(rs):.4f}, max {rs.max():.4f}")
    return dev_tr, dev_all


def main(folder):
    global OUT
    OUT = open("check_out.txt", "w", encoding="utf-8")
    Y = pd.read_parquet(os.path.join(folder, "Y_scaled.parquet"))
    split = pd.read_csv(os.path.join(folder, "split_ids.csv"), dtype={"ID": str})
    scaler = pd.read_csv(os.path.join(folder, "Y_scaler.csv"))
    meta = pd.read_parquet(os.path.join(folder, "metadata.parquet"))
    ids = Y["ID"].astype(str).to_numpy()
    assert (ids == split["ID"].to_numpy()).all(), "Y and split IDs differ"
    assert (ids == meta["ID"].astype(str).to_numpy()).all(), "Y and metadata IDs differ"
    train = split["split"].to_numpy() == "train"
    p(f"rows {len(ids)}, train {train.sum()}, IDs of Y/split/metadata identical and same order: OK")

    p("\n=== 1. Y scaling: fitted on train or on all rows? ===")
    Z = Y[TARGETS].to_numpy(dtype=np.float64)
    check_y_scaling(Z, train)

    p("\n=== 2. Y inverted to ORIGINAL units (z*sd+mean, expm1 if log) ===")
    raw, is_log = invert_y(Z, scaler)
    check_y_original(raw, is_log)
    p("  first 3 rows in original units:")
    p(pd.DataFrame(raw[:3], columns=TARGETS, index=ids[:3]).round(3).to_string())

    p("\n=== 3. GPS placeholder values ===")
    bad = (meta["GPS_LAT"] > 80) | (meta["GPS_LONG"] > 80)
    p(f"  rows with GPS > 80 (likely missing-value code 88.8889): {int(bad.sum())}")

    p("\n=== 4. country x split (random split balance) ===")
    ct = pd.crosstab(meta["country"], split["split"])
    p(ct.to_string())

    for name in ["X_snv.parquet", "X_raw.parquet", "X_sg.parquet"]:
        p(f"\n=== 5. {name}: column standardisation and per-spectrum stats ===")
        xids, names, X = load_x(os.path.join(folder, name))
        p(f"  shape {X.shape}, first/last band {names[0]} / {names[-1]}, NaN {int(np.isnan(X).sum())}")
        assert (xids == ids).all(), f"{name} IDs differ from Y"
        check_x(X, train)
        del X
    p("\nDONE")
    OUT.close()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data")
