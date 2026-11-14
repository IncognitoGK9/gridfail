"""Shared helpers for Paper 4 scripts. All intervals are 95% percentile intervals from a site-level bootstrap (2000 resamples, fixed seed)."""
import numpy as np, pandas as pd, os
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs", "results")   # saved per-site result CSVs
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")                # tables built by these scripts
NB = 2000
def boot_median(v, seed=0, nb=NB):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    if len(v) < 3: return (np.nan, np.nan, np.nan, len(v))
    rg = np.random.default_rng(seed); idx = rg.integers(0, len(v), (nb, len(v)))
    m = np.median(v[idx], axis=1)
    return (float(np.median(v)), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), len(v))
def rd(name): return pd.read_csv(os.path.join(R, name))
