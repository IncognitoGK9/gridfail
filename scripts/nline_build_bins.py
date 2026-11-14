#!/usr/bin/env python3
"""E0 for nLine: daily aggregates -> availability matrix per country.
Usage: python scripts/nline_build_bins.py <raw_root> ghana|sierra-leone <out_dir>"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from gridfail.nline import build_bins
root, country, out = sys.argv[1:4]
t = time.time()
df, info = build_bins(root, country)
os.makedirs(out, exist_ok=True)
df.to_pickle(f"{out}/nline_{country}_bins.pkl"); info.to_csv(f"{out}/nline_{country}_devices.csv")
print(f"{country}: {df.shape[1]} devices x {df.shape[0]} bins, observed {df.notna().mean().mean():.2f}, down share {(df==0).sum().sum()/df.notna().sum().sum():.3f} [{time.time()-t:.0f}s]")
