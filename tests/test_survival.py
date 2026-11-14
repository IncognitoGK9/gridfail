import numpy as np
import pandas as pd
import torch

from gridfail import metrics
from gridfail.survival.data import build_samples, concat
from gridfail.survival.model import HazardNet, adapt_site, discrete_nll, fit, mean_nll, predict_hazards
from gridfail.synthetic import synthetic_availability, true_onset_hazard


def test_nll_matches_hand_computation():
    logits = torch.logit(torch.tensor([[0.2, 0.5, 0.1]]))
    # event at T=2: log(0.5) + log(0.8)
    nll = discrete_nll(logits, torch.tensor([2]), torch.tensor([1]))
    assert float(nll) == np.float32(-(np.log(0.5) + np.log(0.8))) or abs(float(nll) + np.log(0.4)) < 1e-5
    # censored after surviving 2 bins: log(0.8) + log(0.5)
    nll_c = discrete_nll(logits, torch.tensor([2]), torch.tensor([0]))
    assert abs(float(nll_c) + np.log(0.8 * 0.5)) < 1e-5
    # event at T=1: log(0.2)
    assert abs(float(discrete_nll(logits, torch.tensor([1]), torch.tensor([1]))) + np.log(0.2)) < 1e-5


def test_model_learns_known_onset_hazard():
    train = synthetic_availability(days=150, seed=10)
    test = synthetic_availability(days=60, seed=11)
    L, K = 96, 48
    s_tr, s_te = build_samples(train, K=K, L=L), build_samples(test, K=K, L=L)
    torch.manual_seed(0)
    m = HazardNet(n_sites=1, K=K, L=L)
    before = mean_nll(m, s_te)
    hist = fit(m, s_tr, epochs=6, batch=256, seed=0)
    after = mean_nll(m, s_te)
    assert hist[-1] < hist[0]
    assert after["onset"] < before["onset"] - 0.3 and after["duration"] < before["duration"] - 0.1
    # onset probability within 6 h is higher before the evening peak than in the small hours
    ho, _ = predict_hazards(m, s_te)
    up = s_te.state == 0
    p6 = metrics.cum_event_prob(ho, 12)
    hod = (s_te.t0 % 48)
    assert p6[up & (hod == 32)].mean() > 1.4 * p6[up & (hod == 10)].mean()


def test_beats_constant_hazard_on_brier():
    train, test = synthetic_availability(days=150, seed=12), synthetic_availability(days=60, seed=13)
    L = 96
    s_tr, s_te = build_samples(train, L=L), build_samples(test, L=L)
    m = HazardNet(n_sites=1, L=L)
    fit(m, s_tr, epochs=6, seed=1)
    ho, _ = predict_hazards(m, s_te)
    up = s_te.state == 0
    y, ok = metrics.within_h(s_te.T[up], s_te.E[up], 12)
    p = metrics.cum_event_prob(ho[up], 12)[ok]
    ref = np.full(ok.sum(), y[ok].mean())
    assert metrics.bss(p, y[ok], ref) > 0.05


def test_adapt_site_changes_only_new_embedding():
    a = synthetic_availability(days=120, seed=20)
    b = synthetic_availability(days=14, seed=21)
    L = 96
    m = HazardNet(n_sites=3, L=L)
    fit(m, concat([build_samples(a, L=L, site=0), build_samples(a, L=L, site=1)]), epochs=2)
    trunk_before = m.trunk[0].weight.detach().clone()
    emb_before = m.site.weight.detach().clone()
    sb = build_samples(b, L=L, site=2)
    n0 = mean_nll(m, Samples_site(sb, 2))["onset"]
    adapt_site(m, 2, sb, epochs=15)
    n1 = mean_nll(m, Samples_site(sb, 2))["onset"]
    assert torch.equal(trunk_before, m.trunk[0].weight)
    assert torch.equal(emb_before[:2], m.site.weight[:2].detach())
    assert not torch.equal(emb_before[2], m.site.weight[2].detach())
    assert n1 <= n0 + 1e-3


def Samples_site(s, site):
    from gridfail.survival.data import Samples
    return Samples(**{**s.__dict__, "site": np.full(len(s), site, dtype=np.int64)})


def test_weather_attached_to_samples_reaches_the_model():
    a = synthetic_availability(days=60, seed=5)
    s = build_samples(a, L=96)
    s.weather = np.random.default_rng(0).normal(size=(len(s), 16)).astype(np.float32)
    m = HazardNet(n_sites=1, L=96, weather_dim=16, hfeat=True)
    fit(m, s, epochs=1)
    assert np.isfinite(mean_nll(m, s)["onset"])
    assert concat([s, s]).weather.shape == (2 * len(s), 16) and s.subset(s.state == 0).weather.shape[1] == 16
