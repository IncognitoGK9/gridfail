"""Temporal and spatial splits (handover Section 4)."""
from __future__ import annotations

import hashlib

import pandas as pd


def temporal_cutoff(avail: pd.Series, months: int = 6) -> pd.Timestamp:
    """Timestamp from which the last ``months`` months of a site are held out."""
    return avail.index[-1] - pd.DateOffset(months=months)


def temporal_split(avail: pd.Series, months: int = 6):
    c = temporal_cutoff(avail, months)
    return avail[avail.index < c], avail[avail.index >= c]


def spatial_split(site_district: dict[str, str], frac: float = 0.2, salt: str = "gridfail-v0"):
    """Whole districts held out. Deterministic hash of the district name; returns (train, test) site lists."""
    def held(d: str) -> bool:
        h = int(hashlib.sha256((salt + d).encode()).hexdigest(), 16) % 1000
        return h < frac * 1000
    test = [s for s, d in site_district.items() if held(d)]
    train = [s for s in site_district if s not in set(test)]
    return train, test
