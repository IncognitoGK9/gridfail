"""Voltage side-channel (D52): 30-minute mean voltage per site, aligned to the availability bins used everywhere else.
ESMI: mean of the powered minutes (>= 130 V) in each half hour (>= 5 powered minutes).  nLine: v_mean of the bin (>= 8 readings)."""
from __future__ import annotations

import glob
import os
import warnings

import numpy as np
import pandas as pd


def esmi_voltage(data_dir: str, state: str, index: pd.DatetimeIndex, columns, log=print) -> pd.DataFrame:
    from .esmi import MIN_COLS, TZ, norm_name, parse_dates, read_locations
    loc = read_locations(os.path.join(data_dir, "ESMI location information.csv"))
    sites = set(loc[loc["State"] == state]["site"]) & set(map(str, columns))
    parts = {s: [] for s in sites}
    for f in sorted(glob.glob(os.path.join(data_dir, "ESMI*voltage*data*.csv"))):
        for ch in pd.read_csv(f, chunksize=150_000, dtype=str):
            ch["site"] = ch["Location name"].map(norm_name)
            ch = ch[ch["site"].isin(sites)]
            if ch.empty:
                continue
            d = parse_dates(ch["Date"]); hr = pd.to_numeric(ch["Hour"], errors="coerce")
            ok = d.notna() & hr.notna()
            ch, d, hr = ch[ok], d[ok], hr[ok].astype(int)
            v = np.array(ch[MIN_COLS].apply(pd.to_numeric, errors="coerce").to_numpy(float), dtype=float)
            v[v < 130] = np.nan
            base = d.to_numpy("datetime64[ns]") + hr.to_numpy() * np.timedelta64(1, "h")
            for off in (0, 30):
                w = v[:, off:off + 30]; n = (~np.isnan(w)).sum(1)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    m = np.where(n >= 5, np.nanmean(w, 1), np.nan).astype(np.float32)
                ts = base + off * np.timedelta64(1, "m"); names = ch["site"].to_numpy()
                for s in np.unique(names):
                    k = names == s
                    parts[s].append((ts[k], m[k]))
        log(f"  read {os.path.basename(f)}")
    out = {}
    for s, p in parts.items():
        if not p:
            continue
        ser = pd.Series(np.concatenate([x[1] for x in p]), index=pd.DatetimeIndex(np.concatenate([x[0] for x in p]))).sort_index()
        ser = ser[~ser.index.duplicated()]
        ser.index = ser.index.tz_localize(TZ, ambiguous="NaT", nonexistent="NaT")
        ser = ser[ser.index.notna()].tz_convert("UTC")
        out[s] = ser.reindex(index)
    return pd.DataFrame(out).reindex(columns=list(columns))


def nline_voltage(root: str, country: str, index: pd.DatetimeIndex, columns, min_obs: int = 8) -> pd.DataFrame:
    import polars as pl
    col = {str(c): i for i, c in enumerate(columns)}
    mat = np.full((len(index), len(columns)), np.nan, np.float32)
    t0 = np.datetime64(index[0].tz_convert("UTC").tz_localize(None), "m")
    for f in sorted(glob.glob(f"{root}/{country}/*.parquet")):
        d = pl.read_parquet(f)
        if d.height == 0 or "v_mean" not in d.columns:
            continue
        d = d.filter(pl.col("n_obs") >= min_obs)
        if d.height == 0:
            continue
        ids = np.array([col.get(str(x), -1) for x in d["device"].to_list()])
        b = ((d["bin"].to_numpy().astype("datetime64[m]") - t0) // np.timedelta64(30, "m")).astype(np.int64)
        v = d["v_mean"].to_numpy().astype(np.float32)
        ok = (ids >= 0) & (b >= 0) & (b < len(index))
        mat[b[ok], ids[ok]] = v[ok]
    return pd.DataFrame(mat, index=index, columns=list(columns))
