"""E1 (F2 input): mean outage probability by local hour of day, per site, from the built bins.

Usage: PYTHONPATH=src python scripts/f2_profiles.py
Writes docs/results/f2_profiles_<source>.csv with columns site, stratum, h00..h23.
Uses only the bins before each site's test block, so the profile is what a model could know.
Strata come from the M2 per-site files (the same sites and regularity split as Tables I-II).
"""
import sys
import numpy as np
import pandas as pd

SOURCES = [
    ("uttar_pradesh", "data/derived/esmi_uttar_pradesh_bins.pkl", "Asia/Kolkata", "docs/results/uttar_pradesh_m2_sites.csv"),
    ("accra", "data/derived/nline_ghana_bins.pkl", "Africa/Accra", "docs/results/accra_full_m2_sites.csv"),
    ("sierra_leone", "data/derived/nline_sierra-leone_bins.pkl", "Africa/Freetown", "docs/results/sierra_leone_m2_sites.csv"),
]

for tag, pkl, tz, sites_csv in SOURCES:
    strata = pd.read_csv(sites_csv).set_index("site")["stratum"]
    df = pd.read_pickle(pkl)
    hour = df.index.tz_convert(tz).hour.to_numpy()
    rows = []
    for site in strata.index:
        if site not in df.columns:
            continue
        a = df[site].to_numpy(dtype=float)
        valid = df[site].dropna()
        cut = valid.index[-1] - pd.DateOffset(months=6)  # each site's own test block starts here
        a = np.where(df.index < cut, a, np.nan)
        down = (a == 0).astype(float)
        ok = ~np.isnan(a)
        prof = [down[ok & (hour == h)].mean() if (ok & (hour == h)).sum() > 0 else np.nan for h in range(24)]
        rows.append([site, strata[site]] + prof)
    out = pd.DataFrame(rows, columns=["site", "stratum"] + [f"h{h:02d}" for h in range(24)])
    out.to_csv(f"docs/results/f2_profiles_{tag}.csv", index=False)
    print(tag, len(out), "sites written", flush=True)
