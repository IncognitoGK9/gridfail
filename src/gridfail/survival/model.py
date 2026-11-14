"""Discrete-time survival network: onset and duration hazards over K bins, censored NLL (decision D10).
Optional prior logits (D30): logits = f(x) + prior, heads start at zero, so the model starts as the prior
(smoothed climatology for onset, elapsed-time baseline for duration) and learns corrections."""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import Samples


HF_DIM = 8


def history_features(hist: torch.Tensor) -> torch.Tensor:
    """Outage-history summary from the availability window (D34): down fractions over the last 12/48/L bins,
    log bins since last down and since last up, number of up->down transitions in the window, log length of the
    last completed outage, and observed fraction. All derived from ``hist`` so no data change is needed."""
    a, m = hist[:, 0], hist[:, 1]
    d = (1 - a) * m
    L = a.shape[1]
    def frac(n): return d[:, -n:].sum(1) / m[:, -n:].sum(1).clamp(min=1)
    pos = torch.arange(L, device=a.device).unsqueeze(0).float()
    last_dn = torch.where(d > 0, pos, torch.full_like(pos, -1)).max(1).values
    last_up = torch.where((a * m) > 0, pos, torch.full_like(pos, -1)).max(1).values
    since_dn = torch.where(last_dn >= 0, (L - 1 - last_dn), torch.full_like(last_dn, float(L)))
    since_up = torch.where(last_up >= 0, (L - 1 - last_up), torch.full_like(last_up, float(L)))
    trans = ((d[:, 1:] > 0) & (d[:, :-1] == 0)).float().sum(1)
    # last completed outage length: run of downs ending at last_dn when currently up
    cs = torch.cumsum(d, 1)
    run_end = torch.where(d > 0, pos, torch.full_like(pos, -1))
    prev_up_before = torch.where(((a * m) > 0) & (pos < last_dn.unsqueeze(1)), pos, torch.full_like(pos, -1)).max(1).values
    run_len = (last_dn - prev_up_before).clamp(min=0)
    run_len = torch.where(last_dn >= 0, run_len, torch.zeros_like(run_len))
    return torch.stack([frac(12), frac(48), frac(L), torch.log1p(since_dn) / 5, torch.log1p(since_up) / 5,
                        trans / 4, torch.log1p(run_len) / 5, m.mean(1)], 1)


class HazardNet(nn.Module):
    def __init__(self, n_sites: int = 1, K: int = 48, L: int = 336, weather_dim: int = 0,
                 emb: int = 8, hidden: int = 64, zero_init_heads: bool = False, dropout: float = 0.0,
                 hfeat: bool = False):
        super().__init__()
        self.K, self.L, self.weather_dim, self.hfeat = K, L, weather_dim, hfeat
        self.conv = nn.Sequential(nn.Conv1d(2, 16, 9, stride=4, padding=4), nn.ReLU(),
                                  nn.Conv1d(16, 32, 9, stride=4, padding=4), nn.ReLU(),
                                  nn.AdaptiveAvgPool1d(1))
        self.site = nn.Embedding(n_sites, emb)
        nn.init.zeros_(self.site.weight)
        d = 32 + 4 + 2 + emb + weather_dim + (HF_DIM if hfeat else 0)          # conv, calendar, state+log age, site, weather
        self.trunk = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout),
                                   nn.Linear(hidden, hidden), nn.ReLU())
        self.onset = nn.Linear(hidden, K)
        self.dur = nn.Linear(hidden, K)
        if zero_init_heads:
            for h in (self.onset, self.dur):
                nn.init.zeros_(h.weight)
                nn.init.zeros_(h.bias)

    def forward(self, hist, cal, state, age, site, weather=None, prior_o=None, prior_d=None):
        z = [self.conv(hist).squeeze(-1), cal, state.float().unsqueeze(1),
             torch.log1p(age.float()).unsqueeze(1), self.site(site)]
        if self.hfeat:
            z.append(history_features(hist))
        if self.weather_dim:
            z.append(weather)
        h = self.trunk(torch.cat(z, dim=1))
        lo, ld = self.onset(h), self.dur(h)
        if prior_o is not None:
            lo = lo + prior_o
        if prior_d is not None:
            ld = ld + prior_d
        return lo, ld


def discrete_nll(logits: torch.Tensor, T: torch.Tensor, E: torch.Tensor) -> torch.Tensor:
    """Per-sample censored negative log-likelihood of discrete hazards sigmoid(logits).
    Event at T: log h_T + sum_{j<T} log(1-h_j). Censored after surviving T bins: sum_{j<=T} log(1-h_j)."""
    K = logits.shape[1]
    j = torch.arange(1, K + 1, device=logits.device).unsqueeze(0)
    Tm, Ef = T.unsqueeze(1), E.float()
    surv = torch.where(E.bool().unsqueeze(1), j < Tm, j <= Tm).float()
    ll = (surv * F.logsigmoid(-logits)).sum(1)
    ll = ll + Ef * F.logsigmoid(logits).gather(1, (T - 1).unsqueeze(1)).squeeze(1)
    return -ll


def _batch(s: Samples, idx, weather):
    t = lambda x, dt=None: torch.as_tensor(x[idx], dtype=dt)
    if weather is None:
        weather = getattr(s, "weather", None)        # weather attached to the samples (E5)
    return dict(hist=t(s.hist), cal=t(s.cal), state=t(s.state, torch.long), age=t(s.age, torch.long),
                site=t(s.site, torch.long),
                weather=None if weather is None else torch.as_tensor(weather[idx]),
                prior_o=None if s.prior_o is None else t(s.prior_o),
                prior_d=None if s.prior_d is None else t(s.prior_d)), t(s.T, torch.long), t(s.E, torch.long)


def loss_batch(model, s: Samples, idx, weather=None):
    b, T, E = _batch(s, idx, weather)
    lo, ld = model(**b)
    up, dn = b["state"] == 0, b["state"] == 1
    loss = b["hist"].new_zeros(())
    if up.any():
        loss = loss + discrete_nll(lo[up], T[up], E[up]).sum()
    if dn.any():
        loss = loss + discrete_nll(ld[dn], T[dn], E[dn]).sum()
    return loss / len(idx)


@torch.no_grad()
def predict_hazards(model, s: Samples, weather=None, batch: int = 2048):
    """Returns (onset hazards (N,K), duration hazards (N,K)); use the head matching each sample's state."""
    model.eval()
    lo, ld = [], []
    for i in range(0, len(s), batch):
        idx = np.arange(i, min(i + batch, len(s)))
        b, _, _ = _batch(s, idx, weather)
        a, c = model(**b)
        lo.append(torch.sigmoid(a).numpy())
        ld.append(torch.sigmoid(c).numpy())
    return np.concatenate(lo), np.concatenate(ld)


@torch.no_grad()
def mean_nll(model, s: Samples, weather=None) -> dict:
    ho, hd = predict_hazards(model, s, weather)
    out = {}
    for name, m, h in (("onset", s.state == 0, ho), ("duration", s.state == 1, hd)):
        if m.any():
            lg = torch.logit(torch.as_tensor(h[m]).clamp(1e-6, 1 - 1e-6))
            out[name] = float(discrete_nll(lg, torch.as_tensor(s.T[m]), torch.as_tensor(s.E[m])).mean())
    return out


def fit(model, s: Samples, weather=None, epochs: int = 10, lr: float = 3e-3, batch: int = 256,
        seed: int = 0, params=None, weight_decay: float = 1e-5, val: Samples | None = None,
        patience: int = 3, log=None) -> list[float]:
    """Adam on the censored NLL. With ``val`` the best epoch (onset + duration NLL) is restored."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(params if params is not None else model.parameters(), lr=lr, weight_decay=weight_decay)
    hist, best, best_state, bad = [], float("inf"), None, 0
    model.best_epoch = epochs
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(s))
        tot = 0.0
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = loss_batch(model, s, idx, weather)
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(idx)
        hist.append(tot / len(perm))
        if log and val is None:
            log(f"  epoch {ep+1}/{epochs}: train {hist[-1]:.4f}")
        if val is not None:
            v = mean_nll(model, val)
            score = sum(v.values())
            if log:
                log(f"  epoch {ep+1}: train {hist[-1]:.4f} val onset {v.get('onset', float('nan')):.4f} dur {v.get('duration', float('nan')):.4f}")
            if score < best - 1e-5:
                best, best_state, bad = score, copy.deepcopy(model.state_dict()), 0
                model.best_epoch = ep + 1
            else:
                bad += 1
                if bad >= patience:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    return hist


def adapt_site(model: HazardNet, new_site: int, s: Samples, weather=None, epochs: int = 20,
               lr: float = 1e-2, seed: int = 0) -> list[float]:
    """Cold start: tune only the new site's embedding row on N days of that site's own records."""
    for p in model.parameters():
        p.requires_grad_(False)
    model.site.weight.requires_grad_(True)
    keep = model.site.weight.detach().clone()
    s = Samples(**{**s.__dict__, "site": np.full(len(s), new_site, dtype=np.int64)})
    h = fit(model, s, weather, epochs=epochs, lr=lr, seed=seed, params=[model.site.weight], weight_decay=0.0)
    with torch.no_grad():                       # other sites' embeddings stay exactly as they were
        mask = torch.ones(model.site.num_embeddings, dtype=torch.bool)
        mask[new_site] = False
        model.site.weight[mask] = keep[mask]
    for p in model.parameters():
        p.requires_grad_(True)
    return h
