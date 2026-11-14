"""B0 climatology hazard (clock) and B1 elapsed-time duration hazard (decisions D8, D9)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import BIN_MINUTES


def _clock(index: pd.DatetimeIndex, tz: str):
    loc = index.tz_localize("UTC") if index.tz is None else index
    loc = loc.tz_convert(tz)
    return loc.dayofweek.to_numpy(), (loc.hour * 60 + loc.minute).to_numpy() // BIN_MINUTES


class Climatology:
    """P(down at bin | up at previous bin) and P(up | down previous), by (day-of-week, half-hour)."""

    def __init__(self, tz: str = "UTC", shrink: float = 5.0, smooth: bool = False, cell_weight: float = 20.0):
        """smooth=True: hazard = site's smoothed time-of-day profile (+-1 half-hour kernel, pooled over days),
        refined by day-of-week cells with weight ``cell_weight`` (B0s, decision D30). smooth=False is B0 as pre-registered."""
        self.tz, self.shrink, self.smooth, self.cell_weight = tz, shrink, smooth, cell_weight

    def fit(self, avail: pd.Series) -> "Climatology":
        a = avail.to_numpy()
        dow, hod = _clock(avail.index[1:], self.tz)
        prev, cur = a[:-1], a[1:]
        ok = ~np.isnan(prev) & ~np.isnan(cur)
        self.history_bins = int(np.isfinite(a).sum())
        self.onset, self.rest = (np.zeros((7, 48)) for _ in range(2))
        for name, prev_state, ev in (("onset", 1.0, 0.0), ("rest", 0.0, 1.0)):
            risk = ok & (prev == prev_state)
            event = risk & (cur == ev)
            tot_r, tot_e = risk.sum(), event.sum()
            overall = (tot_e + 0.5) / (tot_r + 50.0)
            R, E = np.zeros((7, 48)), np.zeros((7, 48))
            np.add.at(R, (dow[risk], hod[risk]), 1)
            np.add.at(E, (dow[event], hod[event]), 1)
            if self.smooth:
                k = np.array([1, 2, 3, 2, 1], float) / 9.0
                sm = lambda x: sum(w * np.roll(x, d, axis=-1) for w, d in zip(k, (-2, -1, 0, 1, 2)))
                Rh, Eh = sm(R.sum(0)), sm(E.sum(0))
                prof = (Eh + 5.0 * overall) / (Rh + 5.0)
                tab = (E + self.cell_weight * prof[None, :]) / (R + self.cell_weight)
            else:
                tab = (E + self.shrink * overall) / (R + self.shrink)
            setattr(self, name, tab)
        return self

    def _lookup(self, table, origin: pd.Timestamp, K: int):
        idx = pd.date_range(origin + pd.Timedelta(minutes=BIN_MINUTES), periods=K, freq=f"{BIN_MINUTES}min")
        dow, hod = _clock(idx, self.tz)
        return table[dow, hod]

    def onset_hazards(self, origin: pd.Timestamp, K: int = 48):
        return self._lookup(self.onset, origin, K)

    def rest_hazards(self, origin: pd.Timestamp, K: int = 48):
        return self._lookup(self.rest, origin, K)

    def p_up_path(self, origin: pd.Timestamp, up_now: bool, K: int = 48):
        """Exact two-state time-inhomogeneous Markov chain, P(up) at origin+1..K bins."""
        h, r = self.onset_hazards(origin, K), self.rest_hazards(origin, K)
        p, out = (1.0 if up_now else 0.0), []
        for j in range(K):
            p = p * (1 - h[j]) + (1 - p) * r[j]
            out.append(p)
        return np.array(out)


class ElapsedTimeHazard:
    """B1: hazard of restoration after d down bins, pooled over a site's outages."""

    def __init__(self, cap: int = 96, shrink: float = 1.0):
        self.cap, self.shrink = cap, shrink

    def fit(self, avail: pd.Series) -> "ElapsedTimeHazard":
        from .events import outage_events
        ev = outage_events(avail)
        ev = ev[~ev["left_censored"].astype(bool)]
        risk, hit = np.zeros(self.cap + 1), np.zeros(self.cap + 1)
        for D, rc in zip(ev["duration_bins"], ev["right_censored"]):
            m = min(D, self.cap)
            risk[1:m + 1] += 1
            if not rc and D <= self.cap:
                hit[D] += 1
        prior = (hit.sum() + 0.5) / (risk.sum() + 2.0)
        self.r = (hit + self.shrink * prior) / (risk + self.shrink)
        self.n_outages = len(ev)
        return self

    def hazards(self, age: int, K: int = 48):
        d = np.minimum(age + np.arange(K), self.cap)
        return self.r[d]
