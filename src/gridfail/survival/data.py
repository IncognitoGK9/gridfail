"""Availability series -> discrete-time survival samples (onset from up, duration from down)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from .. import BIN_MINUTES, HORIZON_BINS


FIELDS = ("hist", "cal", "state", "age", "T", "E", "t0", "site", "prior_o", "prior_d", "weather")


@dataclass
class Samples:
    hist: np.ndarray      # (N, 2, L) availability (NaN->0) and observed mask
    cal: np.ndarray       # (N, 4) sin/cos hour of day, sin/cos day of week (local time)
    state: np.ndarray     # (N,) 0 = up at origin, 1 = down at origin
    age: np.ndarray       # (N,) bins down so far at origin (0 when up)
    T: np.ndarray         # (N,) time to event or censoring, 1..K
    E: np.ndarray         # (N,) 1 = event observed at T
    t0: np.ndarray        # (N,) origin position in the series
    site: np.ndarray      # (N,) site index
    prior_o: np.ndarray | None = None   # (N, K) onset prior logits (e.g. smoothed climatology)
    prior_d: np.ndarray | None = None   # (N, K) duration prior logits (e.g. elapsed-time baseline)
    weather: np.ndarray | None = None   # (N, W) weather features at the origin (features.weather.weather_features)

    def __len__(self):
        return len(self.T)

    def subset(self, m) -> "Samples":
        return Samples(*(None if getattr(self, f) is None else getattr(self, f)[m] for f in FIELDS))


def _first_hit(a: np.ndarray, origin: np.ndarray, hit: float, K: int):
    """For each origin: first j in 1..K with a[t+j]==hit (event), censored at the last bin before a gap
    or the series end, or alive through K."""
    n = len(a)
    T, E = np.zeros(n, int), np.zeros(n, int)
    alive = origin.copy()
    for j in range(1, K + 1):
        fut = np.full(n, np.nan)
        fut[: n - j] = a[j:]
        ev = alive & (fut == hit)
        ce = alive & np.isnan(fut)
        E[ev], T[ev], T[ce] = 1, j, j - 1
        alive &= ~(ev | ce)
    T[alive] = K
    return T, E


def down_age(a: np.ndarray) -> np.ndarray:
    """Bins down so far at each position; 0 when up or when the run began at the series start or after
    a gap (age unknown -> not used as a duration origin)."""
    n = len(a)
    age = np.zeros(n, int)
    run, known = 0, False
    for i in range(n):
        if a[i] == 0:
            if run == 0:
                known = i > 0 and a[i - 1] == 1
            run += 1
            age[i] = run if known else 0
        else:
            run = 0
    return age


def build_samples(avail: pd.Series, K: int = HORIZON_BINS, L: int = 336, tz: str = "UTC",
                  site: int = 0, stride: int = 1, t_from: int | None = None, t_to: int | None = None) -> Samples:
    a = avail.to_numpy().astype(float)
    n = len(a)
    age = down_age(a)
    up_o = a == 1
    dn_o = (a == 0) & (age > 0)
    T_up, E_up = _first_hit(a, up_o, 0.0, K)
    T_dn, E_dn = _first_hit(a, dn_o, 1.0, K)
    T = np.where(up_o, T_up, T_dn)
    E = np.where(up_o, E_up, E_dn)
    t = np.arange(n)
    ok = (up_o | dn_o) & (T >= 1) & (t >= L - 1)
    if t_from is not None:
        ok &= t >= t_from
    if t_to is not None:
        ok &= t < t_to
    ok &= (t % stride == 0)
    t0 = t[ok]
    pad = np.concatenate([np.full(L - 1, np.nan), a])
    win = sliding_window_view(pad, L)[t0]          # window ending at t0
    mask = (~np.isnan(win)).astype(np.float32)
    hist = np.stack([np.nan_to_num(win, nan=0.0).astype(np.float32), mask], axis=1)
    loc = avail.index[t0]
    loc = loc.tz_localize("UTC") if loc.tz is None else loc
    loc = loc.tz_convert(tz)
    hod = (loc.hour * 60 + loc.minute).to_numpy() / (24 * 60)
    dow = loc.dayofweek.to_numpy() / 7
    cal = np.stack([np.sin(2 * np.pi * hod), np.cos(2 * np.pi * hod),
                    np.sin(2 * np.pi * dow), np.cos(2 * np.pi * dow)], axis=1).astype(np.float32)
    return Samples(hist, cal, (a[t0] == 0).astype(np.int64), age[t0], T[t0], E[t0], t0,
                   np.full(len(t0), site, dtype=np.int64))


def concat(samples: list[Samples]) -> Samples:
    return Samples(*(None if getattr(samples[0], f) is None else np.concatenate([getattr(s, f) for s in samples])
                     for f in FIELDS))


def weather_matrix(weather: pd.DataFrame, times: pd.DatetimeIndex, cols: list[str], ahead_h: int = 6) -> np.ndarray:
    """Per origin: value at the origin hour and mean over the next ``ahead_h`` hours, per column."""
    w = weather[cols].sort_index()
    hr = times.floor("h")
    now = w.reindex(hr).ffill().to_numpy()
    fut = w.rolling(ahead_h, min_periods=1).mean().shift(-ahead_h).reindex(hr).ffill().to_numpy()
    out = np.concatenate([now, fut], axis=1)
    return np.nan_to_num(out).astype(np.float32)
