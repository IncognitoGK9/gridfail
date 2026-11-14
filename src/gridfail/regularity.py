"""Schedule-regularity index: lag-1-day autocorrelation of the down indicator (decision D7)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def regularity_index(avail: pd.Series, lag: int = 48) -> float:
    d = (avail.to_numpy() == 0).astype(float)
    ok = ~np.isnan(avail.to_numpy())
    x, y = d[:-lag], d[lag:]
    m = ok[:-lag] & ok[lag:]
    if m.sum() < 10 or x[m].std() == 0 or y[m].std() == 0:
        return float("nan")
    return float(np.corrcoef(x[m], y[m])[0, 1])


def stratify(indices: dict[str, float]) -> pd.Series:
    """'regular' above the median index across sites, 'irregular' at or below it; NaN sites dropped."""
    s = pd.Series(indices).dropna()
    med = s.median()
    return pd.Series(np.where(s > med, "regular", "irregular"), index=s.index)
