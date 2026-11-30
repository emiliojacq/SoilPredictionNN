"""Seed ensemble: average the predictions of several trained runs (e.g. the 3 seeds).

Reloads each run's best.pth, predicts validation and test, averages the predictions in the
scaled space, reports the ensemble VALIDATION loss (for the keep/reject decision) and saves
the test predictions so compare / summarise / collect_runs can use the ensemble like a run.

Usage (from soil-spectra, PyTorch module loaded; takes about a minute):
    python -m src.ensemble --runs "runs/cnn_snv_plateau_s*" --out runs/cnn_snv_plateau_ens
"""
import argparse, glob, json, os
import numpy as np, pandas as pd, torch
from src.data import get_real_loaders
from src.models.build import build_model
from src.metrics import results_table
from src.postprocess import train_range, clip_to_train


def predict(model, loader):
    model.eval()
    P, T, M = [], [], []
    with torch.no_grad():
        for x, y, m in loader:
            P.append(model(x).numpy()); T.append(y.numpy()); M.append(m.numpy())
    return np.concatenate(P), np.concatenate(T), np.concatenate(M)


def masked_mse(P, T, M):          # same definition as the training loss
    se = (P - T) ** 2 * M
    return float((se.sum(0) / np.maximum(M.sum(0), 1)).mean())


def main(pattern, out):
    folders = sorted(f for f in glob.glob(pattern)
                     if os.path.exists(f"{f}/best.pth") and os.path.exists(f"{f}/config.json"))
    if len(folders) < 2:
        raise SystemExit(f"need at least 2 finished runs, found {folders}")
    cfgs = [json.load(open(f"{f}/config.json")) for f in folders]
    inputs = {(c.get("variant", "snv"), c.get("factor", 20)) for c in cfgs}
    assert len(inputs) == 1, f"members use different inputs: {inputs}"
    variant, factor = inputs.pop()
    loaders, ysc = get_real_loaders("data", variant, factor=factor)

    Pv, Pt = [], []
    for f, c in zip(folders, cfgs):
        m = build_model(c)
        m.load_state_dict(torch.load(f"{f}/best.pth", map_location="cpu", weights_only=True))
        pv, tv, mv = predict(m, loaders["val"])
        pt, tt, mt = predict(m, loaders["test"])
        print(f"{f}: validation loss {masked_mse(pv, tv, mv):.4f}")
        Pv.append(pv); Pt.append(pt)
    val = masked_mse(np.mean(Pv, 0), tv, mv)
    print(f"ENSEMBLE of {len(folders)} runs: validation loss {val:.4f}")

    os.makedirs(out, exist_ok=True)
    P = ysc.inverse(np.mean(Pt, 0))
    T = ysc.inverse(np.where(mt > 0, tt, np.nan))
    np.save(f"{out}/test_pred.npy", P)
    np.save(f"{out}/test_true.npy", T)
    pd.DataFrame([dict(epoch=0, train=np.nan, val=val)]).to_csv(f"{out}/log.csv", index=False)
    json.dump(dict(model="ensemble", members=folders, variant=variant, factor=factor),
              open(f"{out}/config.json", "w"), indent=2)
    lo, hi = train_range("data", variant)
    Pc, _ = clip_to_train(P, lo, hi)
    print(results_table(T, Pc).round(3))
    print(f"saved {out}")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--runs", required=True, help='pattern in quotes, e.g. "runs/cnn_snv_plateau_s*"')
    a.add_argument("--out", required=True)
    a = a.parse_args()
    main(a.runs, a.out)
