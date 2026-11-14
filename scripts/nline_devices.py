#!/usr/bin/env python3
"""Device table (latitude, longitude, district, region) from the nLine daily aggregates, without rebuilding the bins.
Usage: python scripts/nline_devices.py <raw_root> ghana|sierra-leone <out_dir>
Writes <out_dir>/nline_<country>_devices.csv (index = device, columns lat, lon, district, region)."""
import glob, os, sys
import pandas as pd
import polars as pl

root, country, out = sys.argv[1:4]
meta = {}
files = sorted(glob.glob(f"{root}/{country}/*.parquet"))
for i, f in enumerate(files):
    d = pl.read_parquet(f)
    if d.height == 0:
        continue
    cols = [c for c in ("device", "site_latitude", "site_longitude", "district", "region") if c in d.columns]
    for row in d.select(cols).unique("device").iter_rows(named=True):
        meta[row["device"]] = (row.get("site_latitude"), row.get("site_longitude"), row.get("district"), row.get("region"))
    if (i + 1) % 500 == 0:
        print(f"{i+1}/{len(files)} files", flush=True)
info = pd.DataFrame(meta, index=["lat", "lon", "district", "region"]).T
os.makedirs(out, exist_ok=True)
info.to_csv(f"{out}/nline_{country}_devices.csv")
print(f"{country}: {len(info)} devices, {info['district'].nunique()} districts, lat {info.lat.min():.3f}..{info.lat.max():.3f}, lon {info.lon.min():.3f}..{info.lon.max():.3f}")
print(info["district"].value_counts(dropna=False).to_string())
