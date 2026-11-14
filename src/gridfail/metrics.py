"""Scores: Brier skill score, discrete CRPS, bootstrap CI over sites."""
from __future__ import annotations

import numpy as np


def brier(p, y) -> float:
    p, y = np.asarray(p, float), np.asarray(y, float)
    return float(np.mean((p - y) ** 2))


def bss(p, y, p_ref) -> float:
    ref = brier(p_ref, y)
    return float("nan") if ref == 0 else 1.0 - brier(p, y) / ref


def within_h(T, E, h: int):
    """Outcome 'event within h bins'. Returns (y, scoreable): scoreable when the event happened by h
    or the sample was observed alive through h."""
    T, E = np.asarray(T), np.asarray(E)
    y = ((E == 1) & (T <= h)).astype(float)
    ok = ((E == 1) & (T <= h)) | (T >= h)
    return y, ok


def cum_event_prob(h, H: int):
    h = np.asarray(h, float)
    return 1.0 - np.prod(1.0 - h[..., :H], axis=-1)


def crps_discrete(h, T, E) -> float:
    """CRPS of a discrete-time distribution built from hazards h (N,K) against outcomes T in 1..K.
    Scoreable samples only: event observed, or alive through K (outcome K+1)."""
    h, T, E = np.asarray(h, float), np.asarray(T), np.asarray(E)
    K = h.shape[1]
    ok = (E == 1) | (T >= K)
    y = np.where(E == 1, T, K + 1)[ok]
    cdf = 1.0 - np.cumprod(1.0 - h[ok], axis=1)
    k = np.arange(1, K + 1)[None, :]
    ind = (y[:, None] <= k).astype(float)
    return float(np.mean(np.sum((cdf - ind) ** 2, axis=1)))


def bootstrap_ci(values, n: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Percentile CI of the mean of per-site values."""
    v = np.asarray([x for x in values if np.isfinite(x)], float)
    rng = np.random.default_rng(seed)
    means = np.array([rng.choice(v, len(v)).mean() for _ in range(n)])
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))
