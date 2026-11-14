"""Raw records -> 30-minute availability series -> outage event table.

Availability convention: 1.0 = up, 0.0 = down, NaN = gap (never an outage).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import BIN_MINUTES


def voltage_to_bins(voltage: pd.Series, threshold: float = 130.0, bin_minutes: int = BIN_MINUTES,
                    step_minutes: float = 1.0, down_frac: float = 0.5,
                    min_obs_frac: float = 0.5) -> pd.Series:
    """Voltage below ``threshold`` is down. A bin is down when at least ``down_frac`` of its
    observed samples are down, NaN when fewer than ``min_obs_frac`` of its expected samples exist."""
    v = voltage.sort_index()
    obs = v.notna()
    down = (v < threshold).astype(float).where(obs)
    g = down.resample(f"{bin_minutes}min", label="left", closed="left")
    n_obs, frac_down = g.count(), g.mean()
    out = pd.Series(np.where(frac_down >= down_frac, 0.0, 1.0), index=n_obs.index)
    out[(n_obs / (bin_minutes / step_minutes)) < min_obs_frac] = np.nan
    return out


def state_to_bins(times: pd.DatetimeIndex, up: np.ndarray, bin_minutes: int = BIN_MINUTES,
                  down_frac: float = 0.5) -> pd.Series:
    """Irregular up/down observations -> availability bins (used by the API)."""
    s = pd.Series(np.asarray(up, dtype=float), index=pd.DatetimeIndex(times)).sort_index()
    mean_up = s.resample(f"{bin_minutes}min", label="left", closed="left").mean()
    out = pd.Series(np.where((1 - mean_up) >= down_frac, 0.0, 1.0), index=mean_up.index)
    out[mean_up.isna()] = np.nan
    return out


def completeness_filter(avail: pd.Series, min_cov: float = 0.9):
    """Set site-months with < ``min_cov`` observed bins to NaN. Returns (series, report)."""
    key = avail.index.strftime("%Y-%m")
    cov = avail.notna().groupby(key).mean()
    bad = set(cov.index[cov < min_cov])
    out = avail.copy()
    out[np.isin(key, list(bad))] = np.nan
    return out, {"n_months": int(len(cov)), "n_dropped": int(len(bad))}


def outage_events(avail: pd.Series) -> pd.DataFrame:
    """One row per outage (run of down bins).

    left_censored: the outage began at the series start or right after a gap (onset unobserved).
    right_censored: the outage was still running at the series end or hit a gap (end unobserved).
    """
    a = avail.to_numpy()
    n = len(a)
    rows, i = [], 0
    while i < n:
        if a[i] == 0:
            j = i
            while j < n and a[j] == 0:
                j += 1
            rows.append((avail.index[i], j - i, i == 0 or np.isnan(a[i - 1]),
                         j == n or np.isnan(a[j])))
            i = j
        else:
            i += 1
    return pd.DataFrame(rows, columns=["start", "duration_bins", "left_censored", "right_censored"])


def eskom_to_availability(csv_path: str, area: str | None = None, bin_minutes: int = BIN_MINUTES) -> pd.Series:
    """Scheduled load-shedding windows for one area -> availability series (down inside a window)."""
    df = pd.read_csv(csv_path)
    end_col = "finsh" if "finsh" in df.columns else "finish"
    if area is None:
        area = df["area_name"].value_counts().index[0]
    df = df[df["area_name"] == area].copy()
    df["start"] = pd.to_datetime(df["start"], utc=True)
    df[end_col] = pd.to_datetime(df[end_col], utc=True)
    lo = df["start"].min().floor(f"{bin_minutes}min")
    hi = df[end_col].max().ceil(f"{bin_minutes}min")
    idx = pd.date_range(lo, hi, freq=f"{bin_minutes}min", inclusive="left")
    a = np.ones(len(idx))
    for s, e in zip(df["start"], df[end_col]):
        a[(idx >= s) & (idx < e)] = 0.0
    return pd.Series(a, index=idx, name=area)
