"""nLine GridWatch daily aggregates (from scripts/nline_pull_all.py) -> 30-minute availability per device.

Input rows: device, bin (30-min start, UTC), n_obs, n_unpowered, n_lowv (voltage < 130 V), v_mean.
A bin is down when at least ``down_frac`` of its readings have is_powered false (is_powered and voltage < 130 V
agree on 99.7% of Accra bins), and missing when fewer than ``min_obs`` readings exist (about half the 15 expected)."""
from __future__ import annotations

import glob

import numpy as np
import pandas as pd
import polars as pl


def build_bins(root: str, country: str, min_obs: int = 8, down_frac: float = 0.5, min_days: int = 60):
    files = sorted(glob.glob(f"{root}/{country}/*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet files under {root}/{country}")
    t0 = pd.Timestamp(files[0].split("/")[-1][:10])
    codes, idx, val, meta = {}, [], [], {}
    dev_i, bin_i, down = [], [], []
    for f in files:
        d = pl.read_parquet(f)
        if d.height == 0:
            continue
        keep = d.filter(pl.col("n_obs") >= min_obs)
        for dev, lat, lon, dist in d.select(["device", "site_latitude", "site_longitude",
                                             pl.col("district") if "district" in d.columns else pl.lit(None).alias("district")]
                                            ).unique("device").iter_rows():
            meta[dev] = (lat, lon, dist)
        ids = np.array([codes.setdefault(x, len(codes)) for x in keep["device"].to_list()], dtype=np.int32)
        b = ((keep["bin"].to_numpy().astype("datetime64[m]") - np.datetime64(t0.to_datetime64(), "m")) // 30).astype(np.int32)
        v = ((keep["n_unpowered"] / keep["n_obs"]) >= down_frac).to_numpy()
        dev_i.append(ids); bin_i.append(b); down.append(v)
    dev_i, bin_i, down = np.concatenate(dev_i), np.concatenate(bin_i), np.concatenate(down)
    nb = int(bin_i.max()) + 1
    mat = np.full((nb, len(codes)), np.nan, dtype=np.float32)
    mat[bin_i, dev_i] = np.where(down, 0.0, 1.0)
    cols = [None] * len(codes)
    for k, i in codes.items():
        cols[i] = k
    df = pd.DataFrame(mat, columns=cols, index=pd.date_range(t0.tz_localize("UTC"), periods=nb, freq="30min"))
    ok = df.notna().sum() >= min_days * 48
    info = pd.DataFrame(meta, index=["lat", "lon", "district"]).T
    return df.loc[:, ok], info.loc[df.columns[ok]]
