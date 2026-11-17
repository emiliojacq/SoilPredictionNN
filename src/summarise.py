"""Mean ± std over several runs (e.g. seeds) per model, on the SAME test set.

Each group is NAME=pattern; the pattern may contain * to match several run folders.
Every run's predictions are clipped to the TRAIN range and scored with metrics.py.

Usage (from soil-spectra, modules loaded):
    python -m src.summarise --group PLSR=runs/plsr_snv --group "CNN=runs/cnn_snv_plateau_s*" --out runs/summary
"""
import argparse, glob, os
import numpy as np, pandas as pd
from src.config import TARGETS
from src.metrics import results_table
from src.postprocess import train_range, clip_to_train


def main(groups, out):
    os.makedirs(out, exist_ok=True)
    lo, hi = train_range("data", "snv")          # target range of the train rows (same for every variant)
    T_ref, rows = None, []
    for name, pattern in groups.items():
        folders = sorted(f for f in glob.glob(pattern) if os.path.exists(f"{f}/test_pred.npy"))
        if not folders:
            raise SystemExit(f"{name}: no finished runs match '{pattern}'")
        print(f"{name}: {len(folders)} run(s): {', '.join(folders)}")
        for f in folders:
            T = np.load(f"{f}/test_true.npy")
            if T_ref is None:
                T_ref = T
            assert np.allclose(T, T_ref, rtol=1e-4, atol=1e-3, equal_nan=True), f"{f}: different test set"
            P, _ = clip_to_train(np.load(f"{f}/test_pred.npy"), lo, hi)
            tab = results_table(T_ref, P)
            tab["model"], tab["run"] = name, f
            rows.append(tab.rename_axis("target").reset_index())
    per_run = pd.concat(rows)
    per_run.to_csv(f"{out}/per_run.csv", index=False)

    agg = per_run.groupby(["model", "target"])[["R2", "RMSE", "RPIQ"]].agg(["mean", "std", "count"])
    agg.to_csv(f"{out}/mean_std.csv")

    def fmt(metric, digits):
        m = agg[(metric, "mean")].unstack(0)
        s = agg[(metric, "std")].unstack(0)
        n = agg[(metric, "count")].unstack(0)
        txt = m.round(digits).astype(str)
        for c in m.columns:
            for r in m.index:
                if n.loc[r, c] > 1:
                    txt.loc[r, c] = f"{m.loc[r, c]:.{digits}f} ± {s.loc[r, c]:.{digits}f}"
        return txt.loc[TARGETS, list(groups)]

    pd.set_option("display.width", 220)
    print("\nR2 (mean ± std over runs; single runs shown without std)")
    print(fmt("R2", 3))
    print("\nRPIQ")
    print(fmt("RPIQ", 2))
    print(f"\nsaved {out}/per_run.csv and {out}/mean_std.csv")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--group", action="append", required=True, help='NAME=pattern, e.g. "CNN=runs/cnn_snv_plateau_s*"')
    a.add_argument("--out", default="runs/summary")
    a = a.parse_args()
    main(dict(g.split("=", 1) for g in a.group), a.out)
