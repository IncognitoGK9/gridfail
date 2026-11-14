import os

import numpy as np
import pandas as pd
import pytest

from gridfail import events, metrics, regularity, splits
from gridfail.baselines import Climatology, ElapsedTimeHazard
from gridfail.survival.data import build_samples, _first_hit, down_age
from gridfail.synthetic import synthetic_availability, true_onset_hazard

ESKOM = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "eskom", "machine_friendly.csv")


def test_voltage_to_bins_threshold_and_gaps():
    idx = pd.date_range("2024-01-01", periods=90, freq="1min", tz="UTC")
    v = pd.Series(230.0, index=idx)
    v.iloc[30:60] = 50.0            # second bin fully down
    v.iloc[60:90] = np.nan          # third bin gap
    out = events.voltage_to_bins(v)
    assert list(out.iloc[:2]) == [1.0, 0.0]
    assert np.isnan(out.iloc[2])


def test_voltage_missing_is_not_outage():
    idx = pd.date_range("2024-01-01", periods=30, freq="1min", tz="UTC")
    v = pd.Series(np.nan, index=idx)
    assert events.voltage_to_bins(v).isna().all()


def test_outage_events_censoring():
    a = pd.Series([0, 0, 1, 1, 0, 1, 0, np.nan, 0, 0],
                  index=pd.date_range("2024-01-01", periods=10, freq="30min", tz="UTC"), dtype=float)
    ev = events.outage_events(a)
    assert list(ev["duration_bins"]) == [2, 1, 1, 2]
    assert list(ev["left_censored"]) == [True, False, False, True]
    assert list(ev["right_censored"]) == [False, False, True, True]


def test_completeness_filter_drops_sparse_month():
    idx = pd.date_range("2024-01-01", "2024-03-01", freq="30min", inclusive="left", tz="UTC")
    a = pd.Series(1.0, index=idx)
    a[a.index.month == 2] = np.where(np.arange((a.index.month == 2).sum()) % 2 == 0, 1.0, np.nan)
    out, rep = events.completeness_filter(a)
    assert rep == {"n_months": 2, "n_dropped": 1}
    assert out[out.index.month == 2].isna().all() and out[out.index.month == 1].notna().all()


def test_first_hit_targets():
    a = np.array([1, 1, 0, 0, 1, 1, np.nan, 1, 1, 1.0])
    up = a == 1
    T, E = _first_hit(a, up, 0.0, K=4)
    assert (T[0], E[0]) == (2, 1)       # up at 0, down at bin 2
    assert (T[1], E[1]) == (1, 1)
    assert (T[4], E[4]) == (1, 0)       # up at 4, 5 up, 6 NaN -> censored at 1
    assert (T[7], E[7]) == (2, 0)       # runs off the end after 2 bins
    T2, E2 = _first_hit(a, a == 0, 1.0, K=4)
    assert (T2[2], E2[2]) == (2, 1)     # down at 2, up at 4


def test_down_age_unknown_for_left_censored():
    a = np.array([0, 0, 1, 0, 0, 0, 1.0])
    assert list(down_age(a)) == [0, 0, 0, 1, 2, 3, 0]


def test_build_samples_shapes_and_no_leak():
    s = synthetic_availability(days=20, seed=1)
    smp = build_samples(s, L=48)
    assert smp.hist.shape[1:] == (2, 48) and len(smp) > 500
    assert smp.T.min() >= 1 and smp.T.max() <= 48
    # history never includes the future: last history bin equals state at origin
    assert np.all(smp.hist[:, 0, -1] == 1 - smp.state)


def test_climatology_recovers_evening_peak():
    s = synthetic_availability(days=300, seed=2)
    c = Climatology().fit(s)
    hod = np.arange(48)
    truth = true_onset_hazard(hod)
    est = c.onset.mean(axis=0)
    assert np.corrcoef(est, truth)[0, 1] > 0.9
    assert est[40] > 5 * est[10]


def test_p_up_path_properties():
    c = Climatology().fit(synthetic_availability(days=100, seed=3))
    t = pd.Timestamp("2024-06-01 17:00", tz="UTC")
    up = c.p_up_path(t, True)
    dn = c.p_up_path(t, False)
    assert np.all((up >= 0) & (up <= 1)) and np.all((dn >= 0) & (dn <= 1))
    assert dn[0] > 0.1 and up[0] > 0.9
    assert dn[-1] > dn[0]


def test_elapsed_time_hazard_recovers_geometric():
    s = synthetic_availability(days=400, seed=4, rest_p=0.25)
    b1 = ElapsedTimeHazard().fit(s)
    assert abs(b1.r[1:6].mean() - 0.25) < 0.05


def test_regularity_regular_vs_random():
    reg = synthetic_availability(days=200, seed=5)
    rng = np.random.default_rng(0)
    rand = pd.Series((rng.random(len(reg)) > 0.1).astype(float), index=reg.index)
    assert regularity.regularity_index(reg) > regularity.regularity_index(rand)
    st = regularity.stratify({"a": 0.5, "b": 0.1, "c": 0.3, "d": np.nan})
    assert set(st.index) == {"a", "b", "c"} and st["a"] == "regular" and st["b"] == "irregular"


def test_splits():
    s = synthetic_availability(days=400, seed=6)
    tr, te = splits.temporal_split(s, 6)
    assert tr.index.max() < te.index.min() and len(te) > 0
    sd = {f"s{i}": f"d{i % 10}" for i in range(50)}
    tr_s, te_s = splits.spatial_split(sd, 0.3)
    assert not set(tr_s) & set(te_s) and len(tr_s) + len(te_s) == 50
    assert {sd[x] for x in tr_s}.isdisjoint({sd[x] for x in te_s})
    assert (tr_s, te_s) == splits.spatial_split(sd, 0.3)


def test_metrics():
    assert metrics.brier([1, 0], [1, 0]) == 0
    assert metrics.bss([0.5], [1], [0.5]) == 0
    y, ok = metrics.within_h(np.array([2, 5, 12, 12]), np.array([1, 1, 0, 0]), 6)
    assert list(y) == [1, 1, 0, 0] and list(ok) == [True, True, True, True]
    y, ok = metrics.within_h(np.array([3]), np.array([0]), 6)
    assert not ok[0]
    h = np.full((1, 4), 0.5)
    # outcome T=1: cdf=[.5,.75,.875,.9375]; ind=[1,1,1,1]
    exp = (0.5 ** 2 + 0.25 ** 2 + 0.125 ** 2 + 0.0625 ** 2)
    assert metrics.crps_discrete(h, np.array([1]), np.array([1])) == pytest.approx(exp)
    m, lo, hi = metrics.bootstrap_ci([0.1, 0.2, 0.3, 0.4])
    assert lo <= m <= hi


def test_eskom_schedule_builder():
    if not os.path.exists(ESKOM):
        pytest.skip("Eskom CSV not present")
    a = events.eskom_to_availability(ESKOM)
    assert set(np.unique(a.to_numpy())) <= {0.0, 1.0}
    ev = events.outage_events(a)
    assert len(ev) > 0 and (ev["duration_bins"] >= 1).all()
    smp = build_samples(a, L=48, tz="Africa/Johannesburg")
    assert len(smp) > 0
