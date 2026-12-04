"""Steps 4 + 5 - PLSR baseline on the COUNTRY split, evaluated per unseen country.

Same model and component-selection rule as src/plsr.py (number of components
chosen on the validation COUNTRIES only; test countries used once at the end).

Two modes:
  fixed  One fixed split from data/country_split.csv. Outputs pooled test
         metrics (compare with runs/plsr_snv/results.csv from the random
         split) and metrics for each test country separately.
  loco   Leave-one-country-out: each country (with >= --min-n samples) is held
         out in turn and predicted by a model trained on all other countries.
         The number of components is chosen on an inner validation set made of
         whole countries, so the held-out country is never used for selection.
         This gives a score for EVERY country. It costs about
         2 x (number of countries) x (number of targets) PLS fits, so run it on
         the cluster and/or lower --max-comp.

For both modes, a "domain shift" score is reported per country: the average
Mahalanobis distance of its spectra to the training spectra in the first 10
principal components. Countries far from the training data usually have
larger errors.

Usage (from soil-spectra):
    python -m src.plsr_country --mode fixed --variant snv --out runs/plsr_country_snv \
        --compare runs/plsr_snv/results.csv
    python -m src.plsr_country --mode loco  --variant snv --out runs/plsr_loco_snv
    python -m src.plsr_country --mode loco  --countries portugal hungary   # a subset
"""
import argparse, os, time
import numpy as np, pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from src.config import TARGETS
from src.country_data import load_arrays, standardise, read_split
from src.metrics import results_table
from src.postprocess import clip_to_train


# ----------------------------------------------------------------------------
# PLSR with validation-based component selection (same trick as src/plsr.py)
# ----------------------------------------------------------------------------
def fit_select_predict(X, z, tr, va, te, max_comp):
    """Pick n_components on validation rows, refit, predict test rows (scaled space)."""
    ok_tr = tr & ~np.isnan(z)
    ok_va = va & ~np.isnan(z)
    if ok_tr.sum() < 3 or ok_va.sum() < 1:
        raise ValueError(f"too few non-missing rows (train {ok_tr.sum()}, validation {ok_va.sum()})")
    K = int(min(max_comp, X.shape[1], ok_tr.sum() - 1))
    m = PLSRegression(n_components=K, scale=False).fit(X[ok_tr], z[ok_tr])
    S = (X[ok_va] - X[ok_tr].mean(0)) @ m.x_rotations_
    cum = np.cumsum(S * m.y_loadings_[0], axis=1) + z[ok_tr].mean()
    rmse_k = np.sqrt(np.mean((cum - z[ok_va][:, None]) ** 2, axis=0))
    best_k = int(np.argmin(rmse_k)) + 1
    m = PLSRegression(n_components=best_k, scale=False).fit(X[ok_tr], z[ok_tr])
    return m.predict(X[te]).ravel(), best_k, rmse_k, K


def fit_all_targets(X, Z, tr, va, te, max_comp, tag=""):
    pred = np.full((te.sum(), Z.shape[1]), np.nan)
    chosen, curves = {}, []
    for j, t in enumerate(TARGETS):
        t0 = time.time()
        pred[:, j], k, rmse_k, K = fit_select_predict(X, Z[:, j], tr, va, te, max_comp)
        chosen[t] = k
        curves += [dict(target=t, n_components=i + 1, val_rmse_scaled=float(r))
                   for i, r in enumerate(rmse_k)]
        warn = "  <-- at the maximum" if k == K else ""
        print(f"{tag}{t:12s} n_components {k:3d}  val RMSE (scaled) {rmse_k[k-1]:.4f}  "
              f"({time.time() - t0:.0f} s){warn}", flush=True)
    return pred, chosen, curves


# ----------------------------------------------------------------------------
# Domain-shift diagnostic
# ----------------------------------------------------------------------------
def pca_distance(X, tr, n_pc=10, seed=0):
    """Mean Mahalanobis distance (first n_pc PCs of train spectra) for every row."""
    idx = np.flatnonzero(tr)
    rng = np.random.default_rng(seed)
    fit_idx = rng.choice(idx, size=min(len(idx), 5000), replace=False)   # fast + plenty
    pca = PCA(n_components=n_pc, random_state=seed).fit(X[fit_idx])
    scores = pca.transform(X)
    var = scores[tr].var(axis=0, ddof=1)
    return np.sqrt(((scores ** 2) / var).sum(axis=1))


def per_country_table(T, P, country_te, dist_te, extra=None):
    rows = []
    for c in pd.unique(country_te):
        m = country_te == c
        tab = results_table(T[m], P[m]).copy()     # already has an "n" column
        tab.insert(0, "country", c)
        tab["pca_distance"] = float(np.mean(dist_te[m]))
        if extra is not None:
            for k, v in extra.items():
                tab[k] = pd.Series(v)
        rows.append(tab)
    return pd.concat(rows)


# ----------------------------------------------------------------------------
# Mode 1: fixed country split
# ----------------------------------------------------------------------------
def run_fixed(variant, max_comp, out, data_dir, split_file, compare, factor):
    X, Yt, ids, country, log_mask = load_arrays(data_dir, variant, factor)
    s = read_split(split_file or os.path.join(data_dir, "country_split.csv"), ids)
    tr, va, te = s == "train", s == "validation", s == "test"
    X, Z, ysc = standardise(X, Yt, tr, log_mask, copy=False)
    os.makedirs(out, exist_ok=True)
    ysc.to_csv(f"{out}/Y_scaler_country.csv")
    for name, m in [("train", tr), ("validation", va), ("test", te)]:
        print(f"{name:10s} {m.sum():6d} samples  countries: {', '.join(sorted(set(country[m])))}")

    Zte_pred, chosen, curves = fit_all_targets(X, Z, tr, va, te, max_comp)

    P = ysc.inverse(Zte_pred)
    T = ysc.inverse(Z[te])
    Ytr = ysc.inverse(Z[tr])
    results_table(T, P).to_csv(f"{out}/results_unclipped.csv")
    P, n_clip = clip_to_train(P, np.nanmin(Ytr, 0), np.nanmax(Ytr, 0))

    tab = results_table(T, P)
    tab["n_components"] = pd.Series(chosen)
    tab["n_clipped"] = n_clip
    print("\nPooled test metrics (all test countries together):")
    print(tab.round(3))
    tab.to_csv(f"{out}/results.csv")

    dist = pca_distance(X, tr)
    by_c = per_country_table(T, P, country[te], dist[te])
    by_c.to_csv(f"{out}/results_by_country.csv")
    print("\nPer test country:")
    print(by_c.round(3).to_string())
    print("\nMean PCA distance to train spectra: "
          f"train {dist[tr].mean():.2f} | validation {dist[va].mean():.2f} | test {dist[te].mean():.2f}")

    if compare and os.path.exists(compare):
        rnd = pd.read_csv(compare, index_col=0)
        num = [c for c in tab.columns if c in rnd.columns
               and pd.api.types.is_numeric_dtype(tab[c]) and c not in ("n_clipped", "n")]
        cmp_ = tab[num].join(rnd[num], lsuffix="_country", rsuffix="_random")
        cmp_ = cmp_[[f"{c}_{s}" for c in num for s in ("random", "country")]]
        print("\nRandom split vs country split (test set):")
        print(cmp_.round(3).to_string())
        cmp_.to_csv(f"{out}/random_vs_country.csv")

    pd.DataFrame(curves).to_csv(f"{out}/val_curves.csv", index=False)
    pred_df = pd.DataFrame(P, columns=[f"{t}_pred" for t in TARGETS])
    true_df = pd.DataFrame(T, columns=[f"{t}_true" for t in TARGETS])
    pd.concat([pd.DataFrame({"ID": ids[te], "country": country[te]}), true_df, pred_df],
              axis=1).to_csv(f"{out}/test_predictions.csv", index=False)
    np.save(f"{out}/test_pred.npy", P)
    np.save(f"{out}/test_true.npy", T)


# ----------------------------------------------------------------------------
# Mode 2: leave-one-country-out
# ----------------------------------------------------------------------------
def inner_val_countries(country, held_out, frac, seed):
    """Whole countries (not the held-out one) totalling about `frac` of the rest."""
    rng = np.random.default_rng(seed)
    others = pd.Series(country[country != held_out]).value_counts()
    order = rng.permutation(others.index.to_numpy())
    target_n, picked, n = frac * others.sum(), [], 0
    for c in order:
        if n >= target_n:
            break
        if n + others[c] > 1.5 * target_n and picked:   # do not overshoot with a giant
            continue
        picked.append(c)
        n += others[c]
    return picked


def run_loco(variant, max_comp, out, data_dir, min_n, val_frac, seed, only, factor):
    X_raw, Yt, ids, country, log_mask = load_arrays(data_dir, variant, factor)
    os.makedirs(out, exist_ok=True)
    counts = pd.Series(country).value_counts()
    folds = [c for c in counts.index if counts[c] >= min_n]
    if only:
        from src.country_split import code_of           # accepts PT / portugal / PORTUGAL
        wanted = {code_of(o) for o in only}
        folds = [c for c in folds if code_of(c) in wanted]
    print(f"{len(folds)} folds: {folds}  (countries with < {min_n} samples are only used for training)")

    tables, preds = [], []
    for i, c in enumerate(folds):
        te = country == c
        val_c = inner_val_countries(country, c, val_frac, seed + i)
        va = np.isin(country, val_c)
        tr = ~te & ~va
        print(f"\n[{i+1}/{len(folds)}] test {c} (n={te.sum()}) | inner validation {val_c} "
              f"(n={va.sum()}) | train n={tr.sum()}", flush=True)
        X, Z, ysc = standardise(X_raw, Yt, tr, log_mask, copy=True)
        Zp, chosen, _ = fit_all_targets(X, Z, tr, va, te, max_comp, tag=f"  {c} ")
        P = ysc.inverse(Zp)
        T = ysc.inverse(Z[te])
        Ytr = ysc.inverse(Z[tr])
        P, _ = clip_to_train(P, np.nanmin(Ytr, 0), np.nanmax(Ytr, 0))
        dist = pca_distance(X, tr)
        tab = per_country_table(T, P, country[te], dist[te], extra={"n_components": chosen})
        tab["inner_val_countries"] = " ".join(val_c)
        tables.append(tab)
        print(tab.round(3).to_string())
        preds.append(pd.concat([pd.DataFrame({"ID": ids[te], "country": c}),
                                pd.DataFrame(T, columns=[f"{t}_true" for t in TARGETS]),
                                pd.DataFrame(P, columns=[f"{t}_pred" for t in TARGETS])], axis=1))
        # save after every fold so a killed job keeps its progress
        pd.concat(tables).to_csv(f"{out}/loco_results.csv")
        pd.concat(preds).to_csv(f"{out}/loco_predictions.csv", index=False)
        del X, Z

    res = pd.concat(tables)
    res.index.name = "target"
    num = [col for col in res.columns if pd.api.types.is_numeric_dtype(res[col])
           and col not in ("n", "n_components", "pca_distance")]
    summary = res.groupby(level=0)[num].agg(["median", "min", "max"])
    print("\nLOCO summary over held-out countries (median / min / max):")
    print(summary.round(3).to_string())
    summary.to_csv(f"{out}/loco_summary.csv")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--mode", default="fixed", choices=["fixed", "loco"])
    a.add_argument("--variant", default="snv", choices=["raw", "snv", "sg"])
    a.add_argument("--max-comp", type=int, default=210)
    a.add_argument("--out", default=None)
    a.add_argument("--data-dir", default="data")
    a.add_argument("--split-file", default=None, help="fixed mode; default data/country_split.csv")
    a.add_argument("--compare", default="runs/plsr_snv/results.csv",
                   help="fixed mode: random-split results to compare against")
    a.add_argument("--min-n", type=int, default=100, help="loco: smallest country to hold out")
    a.add_argument("--val-frac", type=float, default=0.15, help="loco: inner validation share")
    a.add_argument("--countries", nargs="*", help="loco: only these folds (e.g. to split jobs)")
    a.add_argument("--seed", type=int, default=42)
    a.add_argument("--factor", type=int, default=20, help="band averaging, same as load_real")
    a = a.parse_args()
    out = a.out or f"runs/plsr_{'country' if a.mode == 'fixed' else 'loco'}_{a.variant}"
    if a.mode == "fixed":
        run_fixed(a.variant, a.max_comp, out, a.data_dir, a.split_file, a.compare, a.factor)
    else:
        run_loco(a.variant, a.max_comp, out, a.data_dir, a.min_n, a.val_frac, a.seed, a.countries,
                 a.factor)
