import os
import sys

import numpy as np
import pytest

pytest.importorskip("torch")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
import e9_dispatch as D  # noqa: E402


def _day(seed=0):
    rng = np.random.default_rng(seed)
    up = np.ones(48, bool); up[30:36] = False
    load = np.where((np.arange(48) >= 14) & (np.arange(48) < 36), 4.5, 2.0)
    pv = np.clip(8 * np.sin(np.pi * (np.arange(48) - 12) / 24), 0, None) * (np.arange(48) > 12)
    return up, load, pv


@pytest.mark.parametrize("arch", ["battery", "hybrid"])
def test_oracle_is_a_lower_bound(arch):
    ar = D.ARCH[arch]; up, load, pv = _day()
    j = D.oracle_cost(up, load, pv, ar, 0.5 * ar["cap"])
    for tgt in (ar["smin"] * ar["cap"], ar["cap"], 0.6 * ar["cap"]):
        assert D.simulate(up, load, pv, lambda j_, s: tgt, ar, 0.5 * ar["cap"]) >= j - 1e-6


def test_reserve_grows_with_hazard_and_is_floor_without_risk():
    ar = D.ARCH["battery"]
    cs = np.concatenate([[0.0], np.cumsum(np.full(500, 4.0) * D.DT)])
    pmf = D.dur_pmf_geom(8.0)
    floor = ar["smin"] * ar["cap"]
    assert D.reserve(np.zeros(48), pmf, cs, 0, ar) == floor
    lo = D.reserve(np.full(48, 0.01), pmf, cs, 0, ar); hi = D.reserve(np.full(48, 0.2), pmf, cs, 0, ar)
    assert floor <= lo <= hi <= ar["cap"] and hi > floor


def test_duration_pmfs_sum_to_one():
    assert abs(D.dur_pmf_geom(6.0).sum() - 1) < 1e-9
