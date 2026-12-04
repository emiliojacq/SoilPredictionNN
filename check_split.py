"""Quick check of the country split. Run from the soil-spectra folder:
    python check_split.py
"""
from src.country_data import load_country

X, Z, s, ids, country, ysc = load_country("data", "snv")

print("Spectra:", X.shape[0], "samples x", X.shape[1], "bands")
for name in ["train", "validation", "test"]:
    m = s == name
    print(f"{name:10s} {m.sum():6d} samples  countries: {', '.join(sorted(set(country[m])))}")

one_split_each = all(len(set(s[country == c])) == 1 for c in set(country))
print("\nEvery country is in only one split:", one_split_each)
print("Train spectra centred (should be close to 0):", round(float(abs(X[s == 'train'].mean(0)).max()), 4))
print("\nOK - the loader works." if one_split_each else "\nPROBLEM - a country appears in two splits.")
