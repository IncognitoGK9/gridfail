import numpy as np
from gridfail.operator_rules import hazards_from_cdf, instruction, likely_window, reserve_kwh


def test_hazard_roundtrip():
    h = np.full(48, 0.03)
    cdf = 1 - np.cumprod(1 - h)
    assert np.allclose(hazards_from_cdf(cdf), h)


def test_reserve_monotone_in_risk():
    lo = reserve_kwh(1 - np.cumprod(np.full(48, 0.995)), 2, 20)
    hi = reserve_kwh(1 - np.cumprod(np.full(48, 0.95)), 2, 20)
    assert 4.0 <= lo <= hi <= 20.0


def test_collect_first():
    assert instruction(dict(confidence="zero-shot"), 4, 20).startswith("Collect first")
    assert likely_window(np.zeros(48)) is None
