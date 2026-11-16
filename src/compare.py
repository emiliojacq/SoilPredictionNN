"""Compare models on the SAME test set: one table (CSV) + scatter plots (PNG).

Every model's saved test predictions (original units) are clipped to the
TRAIN range the same way, then scored with the same metrics.py.

Usage (from soil-spectra, PyTorch module loaded):
    python -m src.compare --runs PLSR=runs/plsr_snv CNN=runs/cnn_snv_s42 --out runs/compare_snv
"""
import argparse, os
import numpy as np, pandas as pd
from src.config import TARGETS
from src.metrics import results_table
from src.postprocess import train_range, clip_to_train


def main(runs, out, plot_targets, variant):
    os.makedirs(out, exist_ok=True)
    lo, hi = train_range("data", variant)
    T_ref, preds, tables = None, {}, []
    for name, path in runs.items():
        T = np.load(f"{path}/test_true.npy")
        P = np.load(f"{path}/test_pred.npy")
        if T_ref is None:
            T_ref = T
        # same test samples in the same order, otherwise the comparison is meaningless.
        # The CNN stores targets as float32, so tiny rounding differences are expected
        # (e.g. 0 becomes 1e-7 after expm1): allow those, catch anything bigger.
        diff = float(np.nanmax(np.abs(T - T_ref))) if T.shape == T_ref.shape else np.inf
        print(f"{name}: max |true - reference true| = {diff:.2e}")
        assert np.allclose(T, T_ref, rtol=1e-4, atol=1e-3, equal_nan=True), f"{name}: different test set"
        P, n_clip = clip_to_train(P, lo, hi)
        preds[name] = P
        tab = results_table(T_ref, P)          # identical true values for every model
        tab["n_clipped"] = n_clip
        tab.insert(0, "model", name)
        tables.append(tab)
    long = pd.concat(tables).rename_axis("target").reset_index()
    long.to_csv(f"{out}/comparison_long.csv", index=False)
    wide = long.pivot(index="target", columns="model", values=["R2", "RMSE", "RPIQ"]).loc[TARGETS]
    wide.to_csv(f"{out}/comparison_wide.csv")
    pd.set_option("display.width", 200)
    print(wide.round(3))
    print("\nclipped predictions per model/target:")
    print(long.pivot(index="target", columns="model", values="n_clipped").loc[TARGETS])
    print(f"\nsaved {out}/comparison_long.csv and comparison_wide.csv")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available -> no plots (table is saved)")
        return
    names = list(preds)
    fig, axes = plt.subplots(len(plot_targets), len(names), figsize=(4.2 * len(names), 4 * len(plot_targets)),
                             squeeze=False)
    for r, t in enumerate(plot_targets):
        j = TARGETS.index(t)
        y = T_ref[:, j]
        log_axes = t in ("OC", "CaCO3", "P", "K")
        for c, name in enumerate(names):
            ax = axes[r, c]
            p = preds[name][:, j]
            ev = results_table(T_ref, preds[name]).loc[t]
            yy, pp = (np.maximum(y, 1), np.maximum(p, 1)) if log_axes else (y, p)
            ax.scatter(yy, pp, s=8, alpha=0.35, color="#2a78d6", edgecolors="none")
            lim = [min(yy.min(), pp.min()), max(yy.max(), pp.max())]
            ax.plot(lim, lim, color="#52514e", lw=1, ls="--", label="1:1 line")
            if log_axes:
                ax.set_xscale("log"); ax.set_yscale("log")
            ax.set_title(f"{name}: {t}   R2 {ev.R2:.2f}  RPIQ {ev.RPIQ:.2f}", fontsize=10)
            ax.set_xlabel(f"measured {t}" + (" (log axis, values <1 shown at 1)" if log_axes else ""), fontsize=9)
            ax.set_ylabel(f"predicted {t}", fontsize=9)
            ax.grid(alpha=0.2)
            ax.legend(loc="upper left", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{out}/scatter_test.png", dpi=150)
    print(f"saved {out}/scatter_test.png")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--runs", nargs="+", required=True, help="NAME=run_folder, e.g. CNN=runs/cnn_snv_s42")
    a.add_argument("--out", default="runs/compare_snv")
    a.add_argument("--plot", nargs="+", default=["OC", "pH.in.H2O"])
    a.add_argument("--variant", default="snv")
    a = a.parse_args()
    main(dict(r.split("=", 1) for r in a.runs), a.out, a.plot, a.variant)
