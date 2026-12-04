"""Steps 1 + 2 - analyse the country distribution and design a country-based split.

Design (every sample of a country goes into exactly one split):
  * The largest countries (by default the 2 largest, which should be France and
    Spain) are always in TRAIN. Holding one of them out would remove a large
    share of the training data, and the test score would mostly reflect that
    one country.
  * Very small countries (< --min-holdout-n samples) stay in TRAIN, because
    per-country metrics on a few dozen samples are too noisy to read.
  * The remaining countries are assigned at random to train / validation /
    test, many times. We keep the assignment whose sample fractions are closest
    to 70 / 15 / 15, among those where validation and test each have at least
    --min-countries countries and cover at least 3 European regions
    (North / West / South / East). Requiring several regions stops the test set
    from being, say, only Nordic countries.
  * You can also set the countries by hand with --val / --test.

Outputs (in --out, default data/):
  country_split.csv           ID, country, region, split   <- used by load_country
  country_counts.csv          samples per country + assigned split
  split_target_summary.csv    mean/sd of each target per split (original units)
  figures/                    country bar chart, GPS map, target boxplots

Usage:
    python -m src.country_split
    python -m src.country_split --test PT HU SE --val IE CZ EL   # manual (codes or names)
"""
import argparse, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.config import TARGETS
from src.country_data import SplitYScaler

# Simplified European regions (codes used by LUCAS/Eurostat + ISO alternatives)
REGION = {
    **dict.fromkeys(["DK", "EE", "FI", "IE", "LT", "LV", "SE", "UK", "GB"], "North"),
    **dict.fromkeys(["AT", "BE", "DE", "FR", "LU", "NL"], "West"),
    **dict.fromkeys(["CY", "EL", "GR", "ES", "HR", "IT", "MT", "PT", "SI"], "South"),
    **dict.fromkeys(["BG", "CZ", "HU", "PL", "RO", "SK"], "East"),
}
NAME_TO_CODE = {
    "austria": "AT", "belgium": "BE", "bulgaria": "BG", "croatia": "HR", "cyprus": "CY",
    "czech republic": "CZ", "czechia": "CZ", "denmark": "DK", "estonia": "EE",
    "finland": "FI", "france": "FR", "germany": "DE", "greece": "EL", "hungary": "HU",
    "ireland": "IE", "italy": "IT", "latvia": "LV", "lithuania": "LT", "luxembourg": "LU",
    "malta": "MT", "netherlands": "NL", "poland": "PL", "portugal": "PT", "romania": "RO",
    "slovakia": "SK", "slovak republic": "SK", "slovenia": "SI", "spain": "ES",
    "sweden": "SE", "united kingdom": "UK",
}
SPLIT_COLOURS = {"train": "#4C72B0", "validation": "#DD8452", "test": "#55A868"}


def region_of(country):
    c = str(country).strip()
    code = c.upper() if c.upper() in REGION else NAME_TO_CODE.get(c.lower())
    return REGION.get(code, "Unknown")


# ----------------------------------------------------------------------------
# Step 1 - load and describe
# ----------------------------------------------------------------------------
def load_table(data_dir):
    """Metadata + targets in ORIGINAL units, in the modelling row order (Y_scaled.parquet)."""
    Y_df = pd.read_parquet(os.path.join(data_dir, "Y_scaled.parquet"))
    meta = pd.read_parquet(os.path.join(data_dir, "metadata.parquet"))
    Y_df["ID"] = Y_df["ID"].astype(str)
    meta["ID"] = meta["ID"].astype(str)

    ysc = SplitYScaler.from_csv(os.path.join(data_dir, "Y_scaler.csv"))
    Y_orig = pd.DataFrame(ysc.inverse(Y_df[TARGETS].to_numpy(float)), columns=TARGETS)
    Y_orig.insert(0, "ID", Y_df["ID"].values)

    df = Y_orig.merge(meta.drop_duplicates("ID"), on="ID", how="left", validate="1:1")
    if df["country"].isna().any():
        raise ValueError(f"{df['country'].isna().sum()} samples have no country")
    df["country"] = df["country"].astype(str)
    df["region"] = df["country"].map(region_of)
    unknown = sorted(df.loc[df.region == "Unknown", "country"].unique())
    if unknown:
        print(f"WARNING: no region for {unknown}; add them to REGION in country_split.py")
    return df


def describe(df):
    counts = (df.groupby(["country", "region"]).size().rename("n")
                .reset_index().sort_values("n", ascending=False))
    counts["pct"] = 100 * counts["n"] / counts["n"].sum()
    counts["cum_pct"] = counts["pct"].cumsum()
    print(f"\n{len(df)} samples, {len(counts)} countries")
    print(counts.to_string(index=False, float_format="%.1f"))
    print("\nSamples per region:")
    print(df["region"].value_counts().to_string())
    return counts


# ----------------------------------------------------------------------------
# Step 2 - design the split
# ----------------------------------------------------------------------------
def search_split(counts, force_train, min_holdout_n, frac, min_countries,
                 min_regions, n_trials, seed):
    rng = np.random.default_rng(seed)
    c = counts.set_index("country")
    cand = [k for k in c.index if k not in force_train and c.loc[k, "n"] >= min_holdout_n]
    n = c.loc[cand, "n"].to_numpy(float)
    reg = c.loc[cand, "region"].to_numpy()
    N = c["n"].sum()
    n_reg_avail = len(set(reg) - {"Unknown"})
    need_reg = min(min_regions, n_reg_avail)

    best, best_score = None, np.inf
    for _ in range(n_trials):
        lab = rng.choice(3, size=len(cand), p=frac)       # 0 train, 1 val, 2 test
        ok = True
        for k in (1, 2):
            m = lab == k
            if m.sum() < min_countries or len(set(reg[m]) - {"Unknown"}) < need_reg:
                ok = False
                break
        if not ok:
            continue
        score = abs(n[lab == 1].sum() / N - frac[1]) + abs(n[lab == 2].sum() / N - frac[2])
        if score < best_score:
            best, best_score = lab, score
    if best is None:
        raise RuntimeError("No valid split found; relax --min-countries / --min-regions")

    names = np.array(["train", "validation", "test"])
    assign = dict.fromkeys(c.index, "train")
    assign.update(dict(zip(cand, names[best])))
    return assign


def code_of(country):
    c = str(country).strip()
    return c.upper() if c.upper() in REGION else NAME_TO_CODE.get(c.lower(), c.upper())


def resolve(names, labels):
    """Match 'PT', 'portugal' or 'PORTUGAL' to the label used in the data."""
    out = []
    for nm in names or []:
        hit = [l for l in labels if l.upper() == nm.upper() or code_of(l) == code_of(nm)]
        if not hit:
            raise ValueError(f"Unknown country '{nm}'; available: {sorted(labels)}")
        out.append(hit[0])
    return out


def make_split(df, counts, args):
    labels = list(counts["country"])
    if args.test or args.val:
        assign = dict.fromkeys(labels, "train")
        for k in resolve(args.val, labels):
            assign[k] = "validation"
        for k in resolve(args.test, labels):
            assign[k] = "test"
        print("\nUsing the manual country assignment.")
    else:
        force = list(counts["country"].head(args.n_largest_train)) + resolve(args.force_train, labels)
        print(f"\nForced into train (largest countries): {force}")
        assign = search_split(counts, set(force), args.min_holdout_n,
                              (args.train_frac, args.val_frac, 1 - args.train_frac - args.val_frac),
                              args.min_countries, args.min_regions, args.n_trials, args.seed)
    df["split"] = df["country"].map(assign)
    counts["split"] = counts["country"].map(assign)
    return df, counts


def report(df, counts, out):
    print("\nCountry split:")
    for s in ["train", "validation", "test"]:
        sub = counts[counts.split == s]
        print(f"  {s:10s} {sub.n.sum():6d} samples ({100*sub.n.sum()/counts.n.sum():5.1f}%)"
              f"  {len(sub):2d} countries  regions={sorted(sub.region.unique())}")
        print(f"             {', '.join(sub.country)}")

    summ = (df.groupby("split")[TARGETS].agg(["mean", "std"]).round(3)
              .reindex(["train", "validation", "test"]))
    print("\nTarget mean / sd per split (original units) - large differences = distribution shift:")
    print(summ.T.to_string())
    summ.to_csv(os.path.join(out, "split_target_summary.csv"))

    # values in the held-out countries that fall outside the train range
    tr = df[df.split == "train"]
    rows = []
    for t in TARGETS:
        lo, hi = tr[t].min(), tr[t].max()
        for s in ["validation", "test"]:
            v = df.loc[df.split == s, t]
            rows.append(dict(target=t, split=s, pct_outside_train_range=100 * ((v < lo) | (v > hi)).mean()))
    print("\n% of held-out values outside the training range:")
    print(pd.DataFrame(rows).pivot(index="target", columns="split").round(2).to_string())


def plots(df, counts, out):
    fig_dir = os.path.join(out, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    # 1. samples per country
    c = counts.sort_values("n")
    fig, ax = plt.subplots(figsize=(7, 0.28 * len(c) + 1.5))
    ax.barh(c.country, c.n, color=[SPLIT_COLOURS[s] for s in c.split])
    for s, col in SPLIT_COLOURS.items():
        ax.bar(0, 0, color=col, label=s)
    ax.set_xlabel("Number of samples")
    ax.set_title("LUCAS 2009 samples per country and assigned split")
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "samples_per_country.png"), dpi=150)
    plt.close(fig)

    # 2. map of sample locations (no basemap needed)
    if {"GPS_LONG", "GPS_LAT"} <= set(df.columns):
        fig, ax = plt.subplots(figsize=(7, 7))
        for s, col in SPLIT_COLOURS.items():
            sub = df[df.split == s]
            ax.scatter(sub.GPS_LONG, sub.GPS_LAT, s=2, color=col, label=s, alpha=0.6, linewidths=0)
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.set_aspect(1.4)
        ax.set_title("Sample locations by split")
        ax.legend(frameon=False, markerscale=5)
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, "split_map.png"), dpi=150)
        plt.close(fig)

    # 3. target distribution per country (log1p scale for the skewed targets)
    ysc_log = {"OC", "CaCO3", "P", "K"}
    order = counts.sort_values(["split", "n"], ascending=[True, False]).country.tolist()
    ncol = 2
    nrow = int(np.ceil(len(TARGETS) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(14, 3 * nrow), sharex=True)
    for ax, t in zip(axes.ravel(), TARGETS):
        data = [np.log1p(df.loc[df.country == k, t].dropna()) if t in ysc_log
                else df.loc[df.country == k, t].dropna() for k in order]
        bp = ax.boxplot(data, showfliers=False, patch_artist=True, widths=0.6)
        for patch, k in zip(bp["boxes"], order):
            patch.set_facecolor(SPLIT_COLOURS[counts.set_index("country").loc[k, "split"]])
        ax.set_title(f"log1p({t})" if t in ysc_log else t, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes.ravel()[len(TARGETS):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xticks(range(1, len(order) + 1), order, rotation=90, fontsize=8)
    fig.suptitle("Soil properties by country (colour = split)")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "targets_by_country.png"), dpi=150)
    plt.close(fig)
    print(f"\nFigures written to {fig_dir}")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data-dir", default="data")
    a.add_argument("--out", default=None, help="default: same as --data-dir")
    a.add_argument("--n-largest-train", type=int, default=2,
                   help="the N largest countries are always in train (France, Spain)")
    a.add_argument("--force-train", nargs="*", help="extra countries to keep in train")
    a.add_argument("--min-holdout-n", type=int, default=100,
                   help="countries with fewer samples always stay in train")
    a.add_argument("--train-frac", type=float, default=0.70)
    a.add_argument("--val-frac", type=float, default=0.15)
    a.add_argument("--min-countries", type=int, default=3)
    a.add_argument("--min-regions", type=int, default=3)
    a.add_argument("--n-trials", type=int, default=50000)
    a.add_argument("--seed", type=int, default=42)
    a.add_argument("--val", nargs="*", help="manual: validation countries")
    a.add_argument("--test", nargs="*", help="manual: test countries")
    args = a.parse_args()
    out = args.out or args.data_dir
    os.makedirs(out, exist_ok=True)

    df = load_table(args.data_dir)
    counts = describe(df)
    df, counts = make_split(df, counts, args)
    report(df, counts, out)
    plots(df, counts, out)

    df[["ID", "country", "region", "split"]].to_csv(os.path.join(out, "country_split.csv"), index=False)
    counts.to_csv(os.path.join(out, "country_counts.csv"), index=False)
    print(f"Split written to {os.path.join(out, 'country_split.csv')}")


if __name__ == "__main__":
    main()
