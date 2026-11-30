"""Overview of ALL finished runs: one row per run, plus one row per experiment (mean over seeds).

Decisions (keep / reject a change) are made on the VALIDATION loss; the test R2 is
shown for reporting only.

Usage (from soil-spectra, modules loaded):
    python -m src.collect_runs
Writes runs/overview_runs.csv (per run) and runs/overview_experiments.csv (per experiment).
"""
import glob, json, os, re
import numpy as np, pandas as pd
from src.config import TARGETS
from src.metrics import results_table
from src.postprocess import train_range, clip_to_train

SKIP = ("overfit", "dummy", "timing")          # debug runs, not experiments


def main(pattern="runs/*", out_dir="runs"):
    lo, hi = train_range("data", "snv")
    rows = []
    for f in sorted(glob.glob(pattern)):
        name = os.path.basename(f.rstrip("/"))
        if name.startswith(SKIP) or not os.path.exists(f"{f}/test_pred.npy"):
            continue
        m = re.match(r"(.*)_s(\d+)$", name)       # e.g. cnn_snv_plateau_s42 -> experiment cnn_snv_plateau, seed 42
        exp, seed = (m.group(1), int(m.group(2))) if m else (name, None)
        cfg = json.load(open(f"{f}/config.json")) if os.path.exists(f"{f}/config.json") else {}
        best_val, epochs = np.nan, np.nan
        if os.path.exists(f"{f}/log.csv"):
            log = pd.read_csv(f"{f}/log.csv")
            best_val, epochs = float(log["val"].min()), len(log)
        P, _ = clip_to_train(np.load(f"{f}/test_pred.npy"), lo, hi)
        tab = results_table(np.load(f"{f}/test_true.npy"), P)
        row = dict(experiment=exp, seed=seed, run=f, model=cfg.get("model", "plsr" if "plsr" in name else "cnn"),
                   best_val_loss=best_val, epochs=epochs)
        row.update({f"R2_{t}": float(tab.loc[t, "R2"]) for t in TARGETS})
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(f"{out_dir}/overview_runs.csv", index=False)
    r2_cols = [f"R2_{t}" for t in TARGETS]
    agg = df.groupby("experiment").agg(
        n_seeds=("run", "count"),
        val_loss_mean=("best_val_loss", "mean"),
        val_loss_std=("best_val_loss", "std"),
        epochs_mean=("epochs", "mean"),
        **{c: (c, "mean") for c in r2_cols},
    ).sort_values("val_loss_mean")
    agg.to_csv(f"{out_dir}/overview_experiments.csv")

    pd.set_option("display.width", 250)
    short = agg[["n_seeds", "val_loss_mean", "val_loss_std", "epochs_mean"]].copy()
    short["test_R2_OC"] = agg["R2_OC"]
    short["test_R2_pH_H2O"] = agg["R2_pH.in.H2O"]
    short["test_R2_N"] = agg["R2_N"]
    print("Experiments sorted by validation loss (lower = better; PLSR has no validation loss here)")
    print(short.round(4).to_string())
    print(f"\nsaved {out_dir}/overview_runs.csv and {out_dir}/overview_experiments.csv")


if __name__ == "__main__":
    main()
