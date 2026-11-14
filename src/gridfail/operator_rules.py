"""Operator-screen rules (pure numpy): newsvendor battery reserve from the API's onset curve, and one plain instruction.
Same rule as experiments/e9_dispatch.reserve, with a geometric outage-duration prior (mean set by the operator)."""
from __future__ import annotations

import numpy as np

KPLAN, DMAX = 24, 48          # 12 h of onset bins; outages up to 24 h (half-hour bins)


def _geom_pmf(mean_bins: float) -> np.ndarray:
    p = 1.0 / max(mean_bins, 1.0)
    pmf = p * (1 - p) ** np.arange(DMAX)
    pmf[-1] += max(0.0, 1.0 - pmf.sum())
    return pmf / pmf.sum()


def hazards_from_cdf(onset_cdf) -> np.ndarray:
    S = 1 - np.asarray(onset_cdf, float)
    prev = np.concatenate([[1.0], S[:-1]])
    return np.clip(1 - S / np.maximum(prev, 1e-12), 0, 1)


def reserve_kwh(onset_cdf, load_kw: float, cap_kwh: float, mean_outage_h: float = 3.0, tariff=0.15, unserved=2.0,
                wear=0.05, floor=0.20, eff=0.95) -> float:
    """kWh to hold in the battery now. Covers the outage load at the newsvendor quantile of the 12 h onset x duration distribution."""
    cu, co = unserved - tariff, tariff + wear
    q = cu / (cu + co)
    h = hazards_from_cdf(onset_cdf)[:KPLAN]
    pk = h * np.concatenate([[1.0], np.cumprod(1 - h)[:-1]])
    p_none = float(np.prod(1 - h))
    base = floor * cap_kwh
    if p_none >= q:
        return base
    pmf = _geom_pmf(mean_outage_h * 2)
    ks = np.arange(1, len(h) + 1)[:, None]; ds = np.arange(1, DMAX + 1)[None, :]
    need = load_kw * 0.5 * ds / eff * np.ones_like(ks, float)      # kWh to ride through d bins
    w = (pk[:, None] * pmf[None, :]).ravel(); v = need.ravel()
    o = np.argsort(v); v, w = v[o], w[o]
    cum = p_none + np.cumsum(w)
    i = int(np.searchsorted(cum, q))
    return float(min(cap_kwh, base + v[min(i, len(v) - 1)]))


def likely_window(onset_cdf, thresh=0.25):
    """First half-hour step (1-based) where cumulative outage probability passes thresh, or None."""
    idx = np.where(np.asarray(onset_cdf) >= thresh)[0]
    return int(idx[0]) + 1 if len(idx) else None


def instruction(pred: dict, reserve: float, cap_kwh: float, regime: str | None = None) -> str:
    if pred.get("confidence") == "zero-shot":
        return "Collect first: under 7 days of records. Treat this forecast as climatology; do not change settings yet."
    if pred.get("state_at_origin") == "down":
        c = pred.get("remaining_duration_cdf") or []
        m = next((i + 1 for i, v in enumerate(c) if v >= 0.5), None)
        return "Grid is down. Keep non-essential loads off." + (f" Median restoration in about {m / 2:.1f} h." if m else "")
    w = (pred.get("p_outage_within") or {}).get("6h", 0.0)
    pct = int(round(100 * reserve / cap_kwh)) if cap_kwh else 0
    note = " This site has an irregular supply: the forecast adds little over the time-of-day average." if regime == "irregular" else ""
    if w >= 0.5:
        return f"Outage likely within 6 h ({w:.0%}). Charge the battery to {pct}% now and defer heavy loads." + note
    if w >= 0.25:
        return f"Moderate outage risk within 6 h ({w:.0%}). Hold the battery at {pct}%." + note
    return f"Low outage risk within 6 h ({w:.0%}). Normal operation; battery floor {pct}%." + note
