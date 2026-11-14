"""Synthetic availability series with a known hazard (provenance = synthetic)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import BIN_MINUTES


def true_onset_hazard(hod: np.ndarray) -> np.ndarray:
    """Evening-peak onset hazard used by the generator."""
    return np.where((hod >= 36) & (hod < 44), 0.08, 0.004)


def synthetic_availability(days: int = 120, seed: int = 0, rest_p: float = 0.25,
                           start: str = "2024-01-01", missing_frac: float = 0.0) -> pd.Series:
    rng = np.random.default_rng(seed)
    n = days * 48
    idx = pd.date_range(start, periods=n, freq=f"{BIN_MINUTES}min", tz="UTC")
    hod = np.arange(n) % 48
    h = true_onset_hazard(hod)
    a, up = np.ones(n), True
    for t in range(n):
        if up:
            if rng.random() < h[t]:
                up = False
        else:
            if rng.random() < rest_p:
                up = True
        a[t] = 1.0 if up else 0.0
    if missing_frac > 0:
        a[rng.random(n) < missing_frac] = np.nan
    return pd.Series(a, index=idx, name="synthetic")
