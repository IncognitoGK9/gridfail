"""gridfail-survival-v0 bundle: the pooled network, pooled prior tables, and the site adaptation of E4 (D37).

A bundle holds the weights of a ``HazardNet`` (config C, no weather) trained on many sites, the mean prior tables of
the training sites (used as is for a site with no records, decision D37) and metadata. For a new site the priors are
the site's own tables from its records shrunk towards the pooled tables with weight N / (N + 14), and only the site
embedding is fitted (``adapt_site``). The same code serves the API and the experiments.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from .. import metrics
from ..baselines import Climatology, ElapsedTimeHazard
from .data import Samples, build_samples, concat, down_age
from .model import HazardNet, adapt_site, fit, predict_hazards

K, L, H, SHRINK_DAYS = 48, 96, 12, 14.0
VERSION = "gridfail-survival-v0"


def logit(p):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p)).astype(np.float32)


class Tab:
    """Minimal stand-in for Climatology / ElapsedTimeHazard tables."""
    def __init__(self, **k):
        self.__dict__.update(k)


def blend(site_c, site_b1, pool_c, pool_b1, w):
    c = Tab(onset=w * site_c.onset + (1 - w) * pool_c.onset, rest=w * site_c.rest + (1 - w) * pool_c.rest)
    return c, Tab(r=w * site_b1.r + (1 - w) * pool_b1.r, cap=pool_b1.cap)


def clock_lookup(c, index: pd.DatetimeIndex, t0: np.ndarray, tz: str):
    """Onset hazards (N, K) for origins t0: table value at (day of week, half-hour) of bins t0+1..t0+K."""
    n = len(index)
    ext = pd.date_range(index[0], periods=n + K + 1, freq="30min").tz_convert(tz)
    dow, hod = ext.dayofweek.to_numpy(), (ext.hour * 60 + ext.minute).to_numpy() // 30
    idx = t0[:, None] + np.arange(1, K + 1)[None, :]
    return c.onset[dow[idx], hod[idx]]


def make_samples(ser, c, b1, site_idx, tz, **kw) -> Samples:
    s = build_samples(ser, K=K, L=L, tz=tz, site=site_idx, **kw)
    if len(s):
        s.prior_o = logit(clock_lookup(c, ser.index, s.t0, tz))
        s.prior_d = logit(b1.r[np.minimum(s.age[:, None] + np.arange(K)[None, :], b1.cap)])
    return s


def live_sample(ser: pd.Series, c, b1, site_idx, tz) -> Samples:
    """One sample at the last observed bin of ``ser`` (no outcome: T = 1, E = 0 are placeholders)."""
    a = ser.to_numpy().astype(float)
    n = len(a)
    win = np.concatenate([np.full(L - 1, np.nan), a])[-L:]
    hist = np.stack([np.nan_to_num(win, nan=0.0), (~np.isnan(win)).astype(float)])[None].astype(np.float32)
    loc = ser.index[-1:]
    loc = loc.tz_localize("UTC") if loc.tz is None else loc
    loc = loc.tz_convert(tz)
    hod = (loc.hour * 60 + loc.minute).to_numpy() / 1440
    dow = loc.dayofweek.to_numpy() / 7
    cal = np.stack([np.sin(2 * np.pi * hod), np.cos(2 * np.pi * hod), np.sin(2 * np.pi * dow), np.cos(2 * np.pi * dow)], 1).astype(np.float32)
    down = a[-1] == 0
    age = 0
    if down:                                    # trailing down bins (a lower bound when the run began before the records)
        age = int(len(a) - 1 - np.max(np.where(a != 0)[0])) if (a != 0).any() else n
    s = Samples(hist, cal, np.array([int(down)]), np.array([age]), np.array([1]), np.array([0]),
                np.array([n - 1]), np.array([site_idx]))
    s.prior_o = logit(clock_lookup(c, ser.index, s.t0, tz))
    s.prior_d = logit(b1.r[np.minimum(age + np.arange(K), b1.cap)])[None]
    return s


@dataclass
class Bundle:
    model: HazardNet
    n: int                                      # index of the spare embedding row used for a new site
    pool_c: Tab
    pool_b1: Tab
    meta: dict

    def site_model(self, ser: pd.Series, tz: str, days: float):
        """(model, climatology-like, B1-like, confidence) for a site with ``days`` days of records."""
        if days < 7:
            return self.model, self.pool_c, self.pool_b1, "zero-shot"
        sub = ser.iloc[-48 * int(min(days, 30)):]
        w = min(days, 30) / (min(days, 30) + SHRINK_DAYS)
        c, b1 = blend(Climatology(tz=tz, smooth=True).fit(sub), ElapsedTimeHazard().fit(sub), self.pool_c, self.pool_b1, w)
        m = copy.deepcopy(self.model)
        ad = make_samples(sub, c, b1, self.n, tz, stride=1, t_to=len(sub) - K)
        if len(ad) >= 32:
            adapt_site(m, self.n, ad, epochs=20)
        return m, c, b1, "adapted-7d" if days < 30 else "adapted-30d"

    def predict(self, ser: pd.Series, tz: str):
        """Hazards at the last observed bin: dict with state, age, onset hazards, duration hazards, confidence."""
        days = ser.notna().sum() / 48
        m, c, b1, conf = self.site_model(ser, tz, days)
        s = live_sample(ser, c, b1, self.n, tz)
        ho, hd = predict_hazards(m, s)
        return dict(state="down" if s.state[0] else "up", age=int(s.age[0]), onset=ho[0].astype(float), duration=hd[0].astype(float),
                    restore_prior=b1.r, confidence=conf, history_days=round(float(days), 1))

    def evaluate(self, ser: pd.Series, tz: str, hold_days: int = 7):
        """Pseudo-out-of-sample score on the site's own last ``hold_days`` days (needs 14 days in all)."""
        days = ser.notna().sum() / 48
        cut = len(ser) - 48 * hold_days
        fit_part = ser.iloc[:cut]
        m, c, b1, conf = self.site_model(fit_part, tz, fit_part.notna().sum() / 48)
        c_raw = Climatology(tz=tz).fit(fit_part)
        s = make_samples(ser, c, b1, self.n, tz, stride=1, t_from=cut)
        out = dict(held_out_days=hold_days, fitted_on_days=round(float(fit_part.notna().sum() / 48), 1), confidence=conf)
        up, dn = (s.state == 0), (s.state == 1)
        if len(s) == 0 or up.sum() < 100:
            return dict(out, status="insufficient", note="Too few scoreable up origins in the held-out days.")
        ho, hd = predict_hazards(m, s)
        y, ok = metrics.within_h(s.T[up], s.E[up], H)
        pm = metrics.cum_event_prob(ho[up], H)[ok]
        pr = metrics.cum_event_prob(clock_lookup(c_raw, ser.index, s.t0[up], tz), H)[ok]
        res = dict(out, status="ok", onset_origins=int(ok.sum()), onset_events=int(y[ok].sum()))
        if y[ok].sum() < 3:
            return dict(res, status="insufficient", note="Fewer than 3 failures in the held-out days; skill is not measurable.")
        res["onset_bss_6h_vs_climatology"] = float(metrics.bss(pm, y[ok], pr))
        if dn.sum() >= 10:
            b1_fit = ElapsedTimeHazard().fit(fit_part)
            hb1 = b1_fit.r[np.minimum(s.age[dn][:, None] + np.arange(K)[None, :], b1_fit.cap)]
            cm = metrics.crps_discrete(hd[dn], s.T[dn], s.E[dn]); cb = metrics.crps_discrete(hb1, s.T[dn], s.E[dn])
            res["duration_crps_gain_vs_elapsed_time"] = float(1 - cm / cb); res["duration_origins"] = int(dn.sum())
        res["note"] = ("Positive onset skill means the model beat the site's own time-of-day climatology on the held-out days; "
                       "a week gives a noisy estimate, so treat values within about 0.05 of zero as no difference.")
        return res

    def save(self, path: str):
        torch.save(dict(state=self.model.state_dict(), n=self.n, hidden=self.meta["hidden"], pool_onset=self.pool_c.onset,
                        pool_rest=self.pool_c.rest, pool_r=self.pool_b1.r, cap=self.pool_b1.cap, meta=self.meta), path)

    @staticmethod
    def load(path: str) -> "Bundle":
        d = torch.load(path, map_location="cpu", weights_only=False)
        m = HazardNet(n_sites=d["n"] + 1, K=K, L=L, hidden=d["hidden"], zero_init_heads=True, hfeat=True)
        m.load_state_dict(d["state"]); m.eval()
        return Bundle(m, d["n"], Tab(onset=d["pool_onset"], rest=d["pool_rest"]), Tab(r=d["pool_r"], cap=d["cap"]), d["meta"])


def train_bundle(series: list[tuple[str, pd.Series, str]], hidden: int = 128, epochs: int = 4, stride: int = 4,
                 lr: float = 1e-3, wd: float = 1e-4, drop: float = 0.1, log=print, meta_extra: dict | None = None) -> Bundle:
    """Pool-train config C (history features, no weather) on (name, availability series, timezone) triples."""
    S, cs, b1s = [], [], []
    for i, item in enumerate(series):               # (name, series, tz) or (name, series, tz, stride)
        name, ser, tz = item[:3]
        c = Climatology(tz=tz, smooth=True).fit(ser); b1 = ElapsedTimeHazard().fit(ser)
        s = make_samples(ser, c, b1, i, tz, stride=item[3] if len(item) > 3 else stride, t_to=len(ser) - K)
        if len(s):
            S.append(s); cs.append(c); b1s.append(b1)
    pool_c = Tab(onset=np.mean([c.onset for c in cs], 0), rest=np.mean([c.rest for c in cs], 0))
    pool_b1 = Tab(r=np.mean([b.r for b in b1s], 0), cap=b1s[0].cap)
    n = len(series)
    torch.manual_seed(0)
    m = HazardNet(n_sites=n + 1, K=K, L=L, hidden=hidden, zero_init_heads=True, dropout=drop, hfeat=True)
    fit(m, concat(S), epochs=epochs, lr=lr, batch=512, weight_decay=wd, log=lambda x: log(x))
    with torch.no_grad():
        m.site.weight[n] = m.site.weight[:n].mean(0)
    m.eval()
    meta = dict(version=VERSION, hidden=hidden, epochs=epochs, stride=stride, n_training_sites=n, config="C h128 +history feats, no weather",
                **(meta_extra or {}))
    return Bundle(m, n, pool_c, pool_b1, meta)
