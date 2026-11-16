"""PLSR baseline: one PLSRegression per target, same data/split/metrics as the CNN.

Number of components is chosen per target on the VALIDATION set only
(lowest validation RMSE in the scaled space, the same space the CNN is trained
and early-stopped in). The test set is used once, at the very end.

Usage (from soil-spectra, PyTorch module loaded):
    python -m src.plsr --variant snv --max-comp 210 --out runs/plsr_snv
"""
import argparse, os, time
import numpy as np, pandas as pd
from sklearn.cross_decomposition import PLSRegression
from src.config import TARGETS
from src.data import load_real, YScaler
from src.metrics import results_table
from src.postprocess import clip_to_train


def run(variant, max_comp, out, data_dir="data"):
    X, Z, s, ids, country = load_real(data_dir, variant)
    ysc = YScaler(os.path.join(data_dir, "Y_scaler.csv"))
    tr, va, te = s == "train", s == "validation", s == "test"
    print(f"X {X.shape} | train {tr.sum()} val {va.sum()} test {te.sum()}", flush=True)
    os.makedirs(out, exist_ok=True)

    Zte_pred = np.full((te.sum(), len(TARGETS)), np.nan)
    curves, chosen = [], {}
    for j, t in enumerate(TARGETS):
        t0 = time.time()
        ok_tr = tr & ~np.isnan(Z[:, j])          # only rows where this target is known
        ok_va = va & ~np.isnan(Z[:, j])
        # Fit ONE model with max_comp components. The prediction with only the first k
        # components is the running sum of (score_i * y_loading_i) for i < k; this is
        # exactly what a separate k-component model predicts (checked numerically),
        # but needs one fit instead of max_comp fits.
        K = min(max_comp, X.shape[1])
        m = PLSRegression(n_components=K, scale=False).fit(X[ok_tr], Z[ok_tr, j])
        S = (X[ok_va] - X[ok_tr].mean(0)) @ m.x_rotations_            # validation scores
        cum = np.cumsum(S * m.y_loadings_[0], axis=1) + Z[ok_tr, j].mean()
        rmse_k = np.sqrt(np.mean((cum - Z[ok_va, j][:, None]) ** 2, axis=0))
        for k in range(1, K + 1):
            curves.append(dict(target=t, n_components=k, val_rmse_scaled=float(rmse_k[k - 1])))
        best_k = int(np.argmin(rmse_k)) + 1
        best_rmse = float(rmse_k[best_k - 1])
        # refit with the chosen number of components, predict the test set once
        m = PLSRegression(n_components=best_k, scale=False).fit(X[ok_tr], Z[ok_tr, j])
        Zte_pred[:, j] = m.predict(X[te]).ravel()
        chosen[t] = best_k
        warn = "  <-- at the maximum" if best_k == K else ""
        print(f"{t:12s} best n_components {best_k:3d}  val RMSE (scaled) {best_rmse:.4f}  "
              f"({time.time() - t0:.0f} s){warn}", flush=True)

    P = ysc.inverse(Zte_pred)                   # predictions in ORIGINAL units
    T = ysc.inverse(Z[te])                      # true values in ORIGINAL units
    Ytr = ysc.inverse(Z[tr])
    tab_raw = results_table(T, P)               # before clipping, kept for transparency
    tab_raw.to_csv(f"{out}/results_unclipped.csv")
    P, n_clip = clip_to_train(P, np.nanmin(Ytr, 0), np.nanmax(Ytr, 0))
    tab = results_table(T, P)
    tab["n_components"] = pd.Series(chosen)
    tab["n_clipped"] = n_clip
    print(tab.round(3))
    tab.to_csv(f"{out}/results.csv")
    pd.DataFrame(curves).to_csv(f"{out}/val_curves.csv", index=False)
    np.save(f"{out}/test_pred.npy", P)
    np.save(f"{out}/test_true.npy", T)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--variant", default="snv", choices=["raw", "snv", "sg"])
    a.add_argument("--max-comp", type=int, default=210)
    a.add_argument("--out", default="runs/plsr_snv")
    a = a.parse_args()
    run(a.variant, a.max_comp, a.out)
