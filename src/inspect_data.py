"""inspect_data.py - look at the data files WITHOUT loading the big ones fully.

Usage (from the soil-spectra project folder, PyTorch module loaded):
    python src/inspect_data.py data

Everything printed is also written to inspect_out.txt (UTF-8).
"""
import os
import sys

import numpy as np
import pandas as pd

PEEK = 2000          # rows to peek at in the big X files
FULL_IF_MB = 100     # files smaller than this are read fully
OUT = None

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 12)
pd.set_option("display.max_colwidth", 30)


def p(*args):
    s = " ".join(str(a) for a in args)
    print(s)
    if OUT is not None:
        OUT.write(s + "\n")


def is_id_col(name):
    return "id" in str(name).lower()


def describe_df(df):
    cols = list(df.columns)
    p(f"  columns in frame: {df.shape[1]}, rows in frame: {df.shape[0]}")
    p(f"  first columns: {cols[:6]}")
    p(f"  last columns:  {cols[-6:]}")
    p(f"  dtypes: { {k: int(v) for k, v in df.dtypes.astype(str).value_counts().items()} }")
    nonnum = [c for c in cols if not pd.api.types.is_numeric_dtype(df[c])]
    p(f"  non-numeric columns ({len(nonnum)}): {nonnum[:20]}")
    na = df.isna().sum()
    n_na_cols = int((na > 0).sum())
    p(f"  NaN in these rows: total {int(na.sum())}, columns with any NaN: {n_na_cols}")
    if 0 < n_na_cols <= 30:
        p("  NaN per column:", {k: int(v) for k, v in na[na > 0].items()})
    p("  head:")
    small = df if df.shape[1] <= 12 else pd.concat([df.iloc[:, :6], df.iloc[:, -3:]], axis=1)
    p(small.head().to_string())


def value_counts_low_card(df, max_unique=50, max_cols=15):
    shown = 0
    for c in df.columns:
        if is_id_col(c):
            continue
        nun = df[c].nunique(dropna=False)
        if nun <= max_unique:
            p(f"  value counts of '{c}' ({nun} distinct):")
            vc = df[c].value_counts(dropna=False).head(40)
            p("    " + vc.to_string().replace("\n", "\n    "))
            shown += 1
            if shown >= max_cols:
                p("  (stopped after", max_cols, "columns)")
                break
    if shown == 0:
        p(f"  no columns with <= {max_unique} distinct values")


def numeric_summary(df):
    num = df.select_dtypes("number")
    if num.shape[1] == 0:
        return
    s = pd.DataFrame({"mean": num.mean(), "std": num.std(), "min": num.min(),
                      "max": num.max(), "n_nan": num.isna().sum()})
    p("  per-column summary (ALL rows in frame):")
    p(s.round(4).to_string())


def spectral_check(df):
    """Wavelength grid from column names + per-spectrum mean/std (SNV check)."""
    names = pd.Series([str(c) for c in df.columns])
    wl = pd.to_numeric(names.str.extract(r"(\d+\.?\d*)")[0], errors="coerce")
    spec_mask = wl.notna().values & np.array([pd.api.types.is_numeric_dtype(df[c]) and not is_id_col(c)
                                              for c in df.columns])
    spec_cols = [c for c, m in zip(df.columns, spec_mask) if m]
    w = wl[spec_mask].values
    p(f"  spectral-looking columns: {len(spec_cols)} of {df.shape[1]}")
    if len(spec_cols) < 10:
        p("  too few numeric-named columns; cannot do spectral check")
        return
    d = np.diff(w)
    p(f"  wavelength from names: first {w[0]}, last {w[-1]}, step median {np.median(d):.3f}, "
      f"step min {d.min():.3f}, max {d.max():.3f}")
    X = df[spec_cols].to_numpy(dtype=np.float64)
    p(f"  values: min {np.nanmin(X):.4f}, max {np.nanmax(X):.4f}, NaN count {int(np.isnan(X).sum())}")
    rm = np.nanmean(X, axis=1)
    rs = np.nanstd(X, axis=1, ddof=1)
    q = lambda a: f"min {np.nanmin(a):.4f}, median {np.nanmedian(a):.4f}, max {np.nanmax(a):.4f}"
    p(f"  per-SPECTRUM mean: {q(rm)}")
    p(f"  per-SPECTRUM std:  {q(rs)}")
    cm = np.nanmean(X, axis=0)
    cs = np.nanstd(X, axis=0, ddof=1)
    p(f"  per-WAVELENGTH mean: {q(cm)}")
    p(f"  per-WAVELENGTH std:  {q(cs)}")


def non_wavelength_cols(names):
    """Column names that are NOT pure numbers like '400' or '400.5' (or 'X400.5')."""
    pat = r"^[Xx]?\d+(\.\d+)?$"
    return [str(n) for n in names if not pd.Series([str(n)]).str.match(pat).iloc[0]]


def compare_columns(cols):
    """cols: dict file -> list of non-wavelength column names."""
    for f, c in cols.items():
        p(f"  {f}: {len(c)} non-wavelength columns: {c[:40]}")
    files = list(cols)
    for i in range(len(files)):
        for j in range(i + 1, len(files)):
            shared = sorted(set(cols[files[i]]) & set(cols[files[j]]))
            p(f"  shared {files[i]} & {files[j]}: {shared[:30]}")


def norm_ids(s):
    s = pd.Series(s).astype(str).str.strip()
    return s.str.replace(r"\.0$", "", regex=True)


def compare_ids(ids):
    """ids: dict 'file:col' -> Series of IDs (in file order)."""
    keys = list(ids)
    if len(keys) < 2:
        p("  fewer than 2 ID columns found; alignment must be checked by row order/count")
        return
    for k in keys:
        s = ids[k]
        p(f"  {k}: n={len(s)}, unique={s.nunique()}, first 3={list(s.head(3))}, last 2={list(s.tail(2))}")
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = ids[keys[i]], ids[keys[j]]
            same_order = len(a) == len(b) and bool((a.values == b.values).all())
            common = len(set(a) & set(b))
            p(f"  {keys[i]}  vs  {keys[j]}: same order={same_order}, common IDs={common}")


def read_parquet_peek(path, nrows):
    """Returns (DataFrame, total_rows, pyarrow ParquetFile). Reads fully if small."""
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    md = pf.metadata
    p(f"  rows (total): {md.num_rows}, columns (total): {md.num_columns}, row groups: {md.num_row_groups}")
    pm = pf.schema_arrow.pandas_metadata
    if pm:
        p(f"  pandas index columns stored in file: {pm.get('index_columns')}")
    if os.path.getsize(path) / 1e6 < FULL_IF_MB:
        df = pf.read().to_pandas()
        p("  -> read FULL file")
    else:
        df = next(pf.iter_batches(batch_size=nrows)).to_pandas()
        p(f"  -> read first {len(df)} rows only")
    return df, md.num_rows, pf


def main(folder):
    global OUT
    OUT = open("inspect_out.txt", "w", encoding="utf-8")
    p("Python", sys.version.split()[0], "| pandas", pd.__version__, "| numpy", np.__version__)
    p("Data folder:", folder)
    p("Files in folder:")
    for f in sorted(os.listdir(folder)):
        fp = os.path.join(folder, f)
        if os.path.isfile(fp):
            p(f"  {f:30s} {os.path.getsize(fp) / 1e6:10.1f} MB")

    ids = {}
    cols = {}
    for name in ["X_snv.parquet", "X_raw.parquet", "X_sg.parquet", "Y_scaled.parquet", "metadata.parquet"]:
        path = os.path.join(folder, name)
        p("\n" + "=" * 90 + f"\n{name}\n" + "=" * 90)
        if not os.path.exists(path):
            p("  NOT FOUND")
            continue
        nrows = PEEK if name == "X_snv.parquet" else 500
        df, total, pf = read_parquet_peek(path, nrows)
        describe_df(df)
        cols[name] = non_wavelength_cols(pf.schema_arrow.names)
        id_cols = [c for c in pf.schema_arrow.names if is_id_col(c)]
        for c in id_cols[:3]:
            ids[f"{name}:{c}"] = norm_ids(pf.read(columns=[c]).column(0).to_pandas())
        if name.startswith("X_"):
            spectral_check(df)
        else:
            numeric_summary(df)
            if name == "metadata.parquet":
                value_counts_low_card(df)
        del df

    for name in ["split_ids.csv", "Y_scaler.csv"]:
        path = os.path.join(folder, name)
        p("\n" + "=" * 90 + f"\n{name}\n" + "=" * 90)
        if not os.path.exists(path):
            p("  NOT FOUND")
            continue
        df = pd.read_csv(path)
        p(f"  rows: {len(df)}")
        cols[name] = non_wavelength_cols(df.columns)
        if name == "Y_scaler.csv":
            p("  FULL CONTENT:")
            p(df.to_string())
        else:
            describe_df(df)
            value_counts_low_card(df)
            for c in df.columns:
                if is_id_col(c):
                    ids[f"{name}:{c}"] = norm_ids(df[c])

    p("\n" + "=" * 90 + "\nNON-WAVELENGTH COLUMNS PER FILE AND SHARED BETWEEN FILES\n" + "=" * 90)
    compare_columns(cols)
    p("\n" + "=" * 90 + "\nID ALIGNMENT\n" + "=" * 90)
    compare_ids(ids)
    p("\nDONE")
    OUT.close()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data")
