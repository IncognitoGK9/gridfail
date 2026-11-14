"""ESMI (Prayas) minute-wise voltage CSVs -> 30-minute availability per site (E0).

File layout: one row per location-hour: 'Location name', 'Date', 'Hour', 'Min 0'..'Min 59'.
Voltage < 130 V (the logger writes 0 during an outage) is down; a missing hour or blank minute is a gap.
Timestamps are India local time (UTC+5:30, no daylight saving); output index is UTC.
"""
from __future__ import annotations

import glob
import os
import re

import numpy as np
import pandas as pd

TZ = "Asia/Kolkata"
MIN_COLS = [f"Min {i}" for i in range(60)]


def norm_name(s: str) -> str:
    return re.sub(r"\s*\[offline\]\s*$", "", str(s), flags=re.I).strip().lower()


def read_locations(path: str) -> pd.DataFrame:
    loc = pd.read_csv(path)
    loc["site"] = loc["Location name"].map(norm_name)
    loc["From date"] = pd.to_datetime(loc["From date"], format="%d-%m-%Y", errors="coerce")
    loc["To date"] = pd.to_datetime(loc["To date"], format="%d-%m-%Y", errors="coerce")
    return loc.drop_duplicates("site")


def parse_dates(s: pd.Series) -> pd.Series:
    """dd-mm-yyyy or d/m/yyyy vs m/d/yyyy (decided per file by whether a first field exceeds 12)."""
    s = s.astype(str).str.strip()
    if s.str.contains("/").mean() > 0.5:
        f = s.str.split("/", n=1, expand=True)[0]
        first = pd.to_numeric(f, errors="coerce")
        fmt = "%d/%m/%Y" if (first.max() > 12) else "%m/%d/%Y"
    else:
        fmt = "%d-%m-%Y"
    return pd.to_datetime(s, format=fmt, errors="coerce")


def file_to_bins(path: str, sites: set[str], threshold: float = 130.0, min_obs: int = 15,
                 down_frac: float = 0.5, chunksize: int = 150_000):
    """Yield (site, timestamps (naive IST, ns), avail float32) per chunk; also counts bad rows."""
    bad = 0
    for ch in pd.read_csv(path, chunksize=chunksize, dtype=str):
        ch["site"] = ch["Location name"].map(norm_name)
        ch = ch[ch["site"].isin(sites)]
        if ch.empty:
            continue
        d = parse_dates(ch["Date"])
        hr = pd.to_numeric(ch["Hour"], errors="coerce")
        ok = d.notna() & hr.notna()
        bad += int((~ok).sum())
        ch, d, hr = ch[ok], d[ok], hr[ok].astype(int)
        v = ch[MIN_COLS].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        obs = ~np.isnan(v)
        dn = (v < threshold) & obs
        base = d.to_numpy("datetime64[ns]") + hr.to_numpy() * np.timedelta64(1, "h")
        for k, off in enumerate((0, 30)):
            o = obs[:, off:off + 30].sum(1)
            x = dn[:, off:off + 30].sum(1)
            a = np.where(o >= min_obs, np.where(x / np.maximum(o, 1) >= down_frac, 0.0, 1.0), np.nan)
            yield ch["site"].to_numpy(), base + off * np.timedelta64(1, "m"), a.astype(np.float32), bad


def build_state(data_dir: str, state: str, out_path: str | None = None, log=print) -> dict[str, pd.Series]:
    loc = read_locations(os.path.join(data_dir, "ESMI location information.csv"))
    sub = loc[loc["State"] == state]
    sites = set(sub["site"])
    log(f"{state}: {len(sites)} locations in the location table")
    rec = {s: [] for s in sites}
    files = sorted(glob.glob(os.path.join(data_dir, "ESMI*voltage*data*.csv")))
    bad = 0
    for f in files:
        last = 0
        for name, ts, a, bad_f in file_to_bins(f, sites):
            last = bad_f
            for s in np.unique(name):
                m = name == s
                rec[s].append((ts[m], a[m]))
        bad += last
        log(f"  read {os.path.basename(f)}", flush=True) if log is print else log(f"  read {os.path.basename(f)}")
    out = {}
    for s, parts in rec.items():
        if not parts:
            continue
        ts = np.concatenate([p[0] for p in parts])
        a = np.concatenate([p[1] for p in parts])
        ser = pd.Series(a, index=pd.DatetimeIndex(ts)).sort_index()
        ser = ser[~ser.index.duplicated()]
        ser.index = ser.index.tz_localize(TZ, ambiguous="NaT", nonexistent="NaT")
        ser = ser[ser.index.notna()].tz_convert("UTC")
        full = pd.date_range(ser.index[0], ser.index[-1], freq="30min")
        out[s] = ser.reindex(full)
    log(f"{len(out)} sites with data; {bad} rows with unreadable date or hour")
    if out_path:
        df = pd.DataFrame(out)
        df.index.name = "time_utc"
        df.to_pickle(out_path)
    return out
