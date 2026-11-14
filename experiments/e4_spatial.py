#!/usr/bin/env python3
"""E4: spatial split (whole districts held out) and cold start on the held-out sites (decision D37).
Usage: python experiments/e4_spatial.py <bins.pkl> <devices.csv> <tag>
1. Districts are held out by the deterministic hash in gridfail.splits.spatial_split (sites without a district
   name use their 0.1 degree cell). The pooled model (config C) is trained on the other districts only, up to the
   validation block, with early stopping on those sites' validation block.
2. Each held-out site is scored on its own last 6 months with N days of its own records before that block:
   N = 0   no site-specific fitting: pooled priors (mean of the training sites' tables), mean site embedding;
   N = 7, 30   priors = site tables from the N days, shrunk to the pooled tables with weight N / (N + 14);
               the site embedding (8 numbers) is fitted on those N days, everything else frozen;
   N = all  site priors and embedding from the site's whole history before the test block (in-sample reference).
   Test origins start 48 h into the test block so that the input window never reaches behind the N days.
References are the same as in the temporal split: raw climatology B0 and elapsed-time B1 fitted on the site's
whole history before the test block (so at small N the references know more about the site than the model).
Writes docs/results/<tag>_e4_sites.csv and docs/results/<tag>_e4_summary.json."""
import json, os, sys
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, pandas as pd, torch

from e1_e3 import clock_tables, TZ, K, H
from e3b import L, log, logit, with_priors
from e5_weather import load_sites, CFG
from gridfail import metrics
from gridfail.baselines import Climatology, ElapsedTimeHazard
from gridfail.events import outage_events
from gridfail.regularity import stratify
from gridfail.splits import spatial_split
from gridfail.survival.data import build_samples, concat
from gridfail.survival.model import HazardNet, fit, predict_hazards, adapt_site

NS = [0, 7, 30, "all"]
SHRINK_DAYS = 14.0


class Tab:                                   # minimal stand-ins for Climatology / ElapsedTimeHazard tables
    def __init__(self, **k): self.__dict__.update(k)


def blend(site_c, site_b1, pool_c, pool_b1, w):
    c = Tab(onset=w * site_c.onset + (1 - w) * pool_c.onset, rest=w * site_c.rest + (1 - w) * pool_c.rest)
    return c, Tab(r=w * site_b1.r + (1 - w) * pool_b1.r, cap=pool_b1.cap)


def make(ser, c, b1, site_idx, **kw):
    s = build_samples(ser, K=K, L=L, tz=TZ, site=site_idx, **kw)
    if len(s):
        ho, _ = clock_tables(c, ser.index, s.t0)
        s.prior_o = logit(ho)
        s.prior_d = logit(b1.r[np.minimum(s.age[:, None] + np.arange(K)[None, :], b1.cap)])
    return s


if __name__ == "__main__":
    pkl, devices_csv, tag = sys.argv[1:4]
    STR = int(os.environ.get("GRIDFAIL_STRIDE", "4")); TSTR = int(os.environ.get("GRIDFAIL_TEST_STRIDE", "4"))
    frac = float(os.environ.get("GRIDFAIL_HOLDOUT", "0.2"))
    sites, _, _ = load_sites(pkl, devices_csv, need_coords=False)
    for s in sites:
        d = s.get("district")
        if not isinstance(d, str) or not d.strip():
            d = f"cell_{round(s.get('lat', float('nan')), 1)}_{round(s.get('lon', float('nan')), 1)}"
        s["district"] = d
    dmap = {s["name"]: s["district"] for s in sites}
    while True:                              # raise the held-out share in steps until at least 10% of sites are held out
        tr_names, te_names = spatial_split(dmap, frac)
        if len(te_names) >= 0.1 * len(sites) or frac >= 0.6:
            break
        frac = round(frac + 0.1, 2)
    te_set = set(te_names)
    train = [s for s in sites if s["name"] not in te_set]; held = [s for s in sites if s["name"] in te_set]
    for i, s in enumerate(train):
        s["idx"] = i
    n = len(train)
    held_d = sorted({s["district"] for s in held})
    log(f"{len(sites)} eligible sites in {len(set(dmap.values()))} districts; held out {len(held)} sites in {len(held_d)} districts (hash share {frac}): {held_d}")
    if not held or not train:
        sys.exit("spatial split is empty on one side")
    # ---- pooled model on the training districts
    tr, va, cs, b1s = [], [], [], []
    for s in train:
        a, c, b1 = with_priors(s, s["vpos"], dict(stride=STR, t_to=s["vpos"] - K)); tr.append(a); cs.append(c); b1s.append(b1)
        b, _, _ = with_priors(s, s["vpos"], dict(stride=2, t_from=s["vpos"], t_to=s["cpos"] - K)); va.append(b)
    pool_c = Tab(onset=np.mean([c.onset for c in cs], 0), rest=np.mean([c.rest for c in cs], 0))
    pool_b1 = Tab(r=np.mean([b.r for b in b1s], 0), cap=b1s[0].cap)
    S_tr, S_va = concat(tr), concat(va)
    log(f"train samples {len(S_tr)}, validation samples {len(S_va)}")
    torch.manual_seed(0)
    m = HazardNet(n_sites=n + 1, K=K, L=L, hidden=CFG["hidden"], zero_init_heads=True, dropout=CFG["drop"], hfeat=True)
    fit(m, S_tr, epochs=12, lr=CFG["lr"], batch=512, weight_decay=CFG["wd"], val=S_va, patience=2, log=log)
    log(f"pooled model: best epoch {m.best_epoch}")
    del S_tr, S_va, tr, va
    mean_emb = m.site.weight[:n].detach().mean(0).clone()
    base_state = {k: v.clone() for k, v in m.state_dict().items()}
    # ---- held-out sites
    rows = []
    for j, s in enumerate(held):
        ser, cpos = s["ser"], s["cpos"]
        hist = ser.iloc[:cpos]
        c_full, b1_full = Climatology(tz=TZ).fit(hist), ElapsedTimeHazard().fit(hist)
        h_const = len(outage_events(hist)) / max(float((hist == 1).sum()), 1)
        for N in NS:
            m.load_state_dict(base_state)
            with torch.no_grad():
                m.site.weight[n] = mean_emb
            if N == 0:
                c, b1 = pool_c, pool_b1
            else:
                lo = 0 if N == "all" else max(cpos - 48 * N, 0)
                sub = ser.iloc[lo:cpos]
                w = 1.0 if N == "all" else N / (N + SHRINK_DAYS)
                c, b1 = blend(Climatology(tz=TZ, smooth=True).fit(sub), ElapsedTimeHazard().fit(sub), pool_c, pool_b1, w)
                ad = make(sub, c, b1, n, stride=STR if N == "all" else 1, t_to=len(sub) - K)
                if len(ad) >= 32:
                    adapt_site(m, n, ad, epochs=5 if N == "all" else 20)
            te = make(ser, c, b1, n, stride=TSTR, t_from=cpos + L - 1)
            up, dn = te.state == 0, te.state == 1
            if up.sum() < 200 or dn.sum() < 20:
                continue
            ho, hd = predict_hazards(m, te)
            y, ok = metrics.within_h(te.T[up], te.E[up], H)
            pm = metrics.cum_event_prob(ho[up], H)[ok]
            pp = metrics.cum_event_prob(1 / (1 + np.exp(-te.prior_o[up])), H)[ok]
            h_raw, _ = clock_tables(c_full, ser.index, te.t0)
            pr = metrics.cum_event_prob(h_raw[up], H)[ok]
            pc = np.full(ok.sum(), 1 - (1 - h_const) ** H)
            hb1 = b1_full.r[np.minimum(te.age[dn][:, None] + np.arange(K)[None, :], b1_full.cap)]
            cm = metrics.crps_discrete(hd[dn], te.T[dn], te.E[dn]); cb = metrics.crps_discrete(hb1, te.T[dn], te.E[dn])
            cp = metrics.crps_discrete(1 / (1 + np.exp(-te.prior_d[dn])), te.T[dn], te.E[dn])
            rows.append(dict(site=s["name"], district=s["district"], reg=s["reg"], N=str(N), onset_n=int(ok.sum()),
                             bss_m_vs_b0=metrics.bss(pm, y[ok], pr), bss_m_vs_const=metrics.bss(pm, y[ok], pc),
                             bss_prior_vs_b0=metrics.bss(pp, y[ok], pr), bss_m_vs_prior=metrics.bss(pm, y[ok], pp),
                             dur_n=int(dn.sum()), crps_gain=1 - cm / cb, crps_gain_prior=1 - cp / cb, crps_gain_vs_prior=1 - cm / cp))
        if (j + 1) % 25 == 0:
            log(f"  {j+1}/{len(held)} held-out sites")
    res = pd.DataFrame(rows)
    strata = stratify({s["name"]: s["reg"] for s in sites})      # median over all eligible sites, as in the temporal split
    res["stratum"] = res.site.map(strata)
    summ = dict(held_out_districts=held_d, holdout_share=frac, n_train_sites=n, n_held_sites=len(held), best_epoch=m.best_epoch,
                stride=STR, test_stride=TSTR, by_N={})
    for N in NS:
        g0 = res[res.N == str(N)]
        out = {}
        for nm, g in [("all", g0)] + [(k, g0[g0.stratum == k]) for k in ("irregular", "regular")]:
            if not len(g): continue
            b, c = metrics.bootstrap_ci(g.bss_m_vs_b0.tolist()), metrics.bootstrap_ci(g.crps_gain.tolist())
            out[nm] = dict(n_sites=len(g), bss_vs_b0_median=float(g.bss_m_vs_b0.median()), bss_vs_b0_mean=b[0], bss_vs_b0_ci=b[1:],
                           share_bss_vs_b0_ge_0_10=float((g.bss_m_vs_b0 >= .10).mean()),
                           bss_vs_const_median=float(g.bss_m_vs_const.median()), bss_prior_vs_b0_median=float(g.bss_prior_vs_b0.median()),
                           bss_vs_prior_median=float(g.bss_m_vs_prior.median()),
                           crps_gain_median=float(g.crps_gain.median()), crps_gain_mean=c[0], crps_gain_ci=c[1:],
                           share_crps_gain_ge_0_10=float((g.crps_gain >= .10).mean()), crps_gain_prior_median=float(g.crps_gain_prior.median()))
        summ["by_N"][str(N)] = out
    ref = summ["by_N"].get("all", {})
    summ["retention_vs_all"] = {str(N): {st: dict(onset=(v["bss_vs_b0_mean"] / ref[st]["bss_vs_b0_mean"]) if ref.get(st, {}).get("bss_vs_b0_mean", 0) > 0 else None,
                                                  duration=(v["crps_gain_mean"] / ref[st]["crps_gain_mean"]) if ref.get(st, {}).get("crps_gain_mean", 0) > 0 else None)
                                         for st, v in summ["by_N"][str(N)].items()} for N in NS[:-1]}
    os.makedirs("docs/results", exist_ok=True)
    res.to_csv(f"docs/results/{tag}_e4_sites.csv", index=False)
    json.dump(summ, open(f"docs/results/{tag}_e4_summary.json", "w"), indent=2)
    log(f"held out: {held_d}")
    print(f"{'N':>4} {'stratum':>10} {'sites':>5} {'BSS med':>8} {'BSS mean':>9} {'>=0.10':>7} {'prior BSS':>9} {'CRPS gain mean':>15} {'>=10%':>6}")
    for N in NS:
        for st, v in summ["by_N"][str(N)].items():
            print(f"{str(N):>4} {st:>10} {v['n_sites']:>5} {v['bss_vs_b0_median']:>8.4f} {v['bss_vs_b0_mean']:>9.4f} {v['share_bss_vs_b0_ge_0_10']:>7.2f} {v['bss_prior_vs_b0_median']:>9.4f} {v['crps_gain_mean']:>15.4f} {v['share_crps_gain_ge_0_10']:>6.2f}")
    print("retention vs N=all (ratio of means; None when the reference is not positive):", json.dumps(summ["retention_vs_all"]))
