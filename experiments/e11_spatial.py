#!/usr/bin/env python3
"""E11 cross-site contagion (D52). Does the live state of NEIGHBOURING sites predict a site's own outage onset, especially at
irregular sites where its own history does not?  B3 = E6's LightGBM (own history, clock, prior, weather).  B3N = B3 + neighbour
features at the origin (known at forecast time): share of the K=10 nearest sites down now, in the last 1 h and 3 h, newly down
in the last 2 h, share of the 3 nearest down, region-wide share down, mean neighbour distance.  Same splits, stride, rounds
protocol and scoring as E6 (BSS vs raw climatology B0 at 6 h, site bootstrap).  Usage: python experiments/e11_spatial.py <bins.pkl> <devices.csv> <tag>
Writes docs/results/<tag>_e11_sites.csv and <tag>_e11_summary.json."""
import json, os, sys
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, pandas as pd
import e6_e10 as E
from e1_e3 import clock_tables, K, H
from e3b import log
from e5_weather import load_sites, attach_weather, samples, extras
from gridfail import metrics
from gridfail.regularity import stratify
from gridfail.survival.data import concat

NB = 10
NAMES = ["nb_now", "nb_near3", "nb_1h", "nb_3h", "nb_new2h", "all_now", "nb_dist_km", "nb_valid"]


def build(sites):
    gi = sites[0]["ser"].index
    for s in sites[1:]:
        gi = gi.union(s["ser"].index)
    A = np.full((len(gi), len(sites)), np.nan, np.float32)
    for j, s in enumerate(sites):
        A[gi.get_indexer(s["ser"].index), j] = s["ser"].to_numpy(float)
    la, lo = np.radians([s["lat"] for s in sites]), np.radians([s["lon"] for s in sites])
    a = np.sin((la[:, None] - la[None]) / 2) ** 2 + np.cos(la)[:, None] * np.cos(la)[None] * np.sin((lo[:, None] - lo[None]) / 2) ** 2
    d = 6371 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    np.fill_diagonal(d, np.inf)
    nn = np.argsort(d, 1)[:, :min(NB, len(sites) - 1)]
    down = (A == 0).astype(np.float32); valid = (~np.isnan(A)).astype(np.float32)
    return dict(gi=gi, down=down, valid=valid, cs=np.cumsum(down, 0, dtype=np.float32), cv=np.cumsum(valid, 0, dtype=np.float32),
                nn=nn, dist=np.take_along_axis(d, nn, 1))


def neigh_feats(N, sites, S):
    g = np.empty(len(S), int)
    for i in np.unique(S.site):
        m = S.site == i
        g[m] = N["gi"].get_indexer(sites[i]["ser"].index[S.t0[m]])
    nb = N["nn"][S.site]; k3 = nb[:, :3]
    dn, va, cs, cv = N["down"], N["valid"], N["cs"], N["cv"]
    def frac(cols, w):
        g0 = np.maximum(g - w, 0)
        num = cs[g[:, None], cols] - cs[g0[:, None], cols]; den = cv[g[:, None], cols] - cv[g0[:, None], cols]
        return (num / np.maximum(den, 1)).mean(1)
    now = lambda cols: (dn[g[:, None], cols] * va[g[:, None], cols]).sum(1) / np.maximum(va[g[:, None], cols].sum(1), 1)
    g4 = np.maximum(g - 4, 0)
    new = (dn[g[:, None], nb] * (1 - dn[g4[:, None], nb]) * va[g[:, None], nb]).sum(1) / np.maximum(va[g[:, None], nb].sum(1), 1)
    allnow = (dn[g] * va[g]).sum(1) / np.maximum(va[g].sum(1), 1)
    return np.stack([now(nb), now(k3), frac(nb, 2), frac(nb, 6), new, allnow, N["dist"][S.site].mean(1),
                     va[g[:, None], nb].sum(1)], 1).astype(np.float32)


def run(sites, tag, STR, TSTR):
    N = build(sites)
    S_tr = concat([samples(s, s["vpos"], dict(stride=STR, t_to=s["vpos"] - E.K)) for s in sites])
    S_va = concat([samples(s, s["vpos"], dict(stride=2, t_from=s["vpos"], t_to=s["cpos"] - E.K)) for s in sites])
    log(f"train {len(S_tr)}, validation {len(S_va)}")
    def X(S, kind):
        x, y, m = E.design(S, "B3")
        if kind == "B3N":
            x = np.hstack([x, neigh_feats(N, sites, S.subset(m))])
        return x, y, m
    rounds = {}
    for kind in ("B3", "B3N"):
        a, ya, _ = X(S_tr, kind); b, yb, _ = X(S_va, kind)
        rounds[kind] = E.fit_gbm(a, ya, b, yb); log(f"{kind}: {rounds[kind]} rounds, {a.shape[1]} features")
    del S_tr, S_va
    S_tr = concat([samples(s, s["cpos"], dict(stride=STR, t_to=s["cpos"] - E.K)) for s in sites])
    S_te = concat([samples(s, s["cpos"], dict(stride=TSTR, t_from=s["cpos"])) for s in sites])
    ex = extras(sites, "cpos")
    preds = {}
    for kind in ("B3", "B3N"):
        a, ya, _ = X(S_tr, kind); spec = E.final_gbm(a, ya, rounds[kind])
        x, _, mm = X(S_te, kind)
        p = np.full(len(S_te), np.nan); p[mm] = E.predict_gbm(spec, x); preds[kind] = p
        log(f"{kind}: test scored")
    rows = []
    for idx in np.unique(S_te.site):
        mk = S_te.site == idx; sub = S_te.subset(mk); up, dn = sub.state == 0, sub.state == 1
        if up.sum() < 200 or dn.sum() < 20:
            continue
        site = sites[idx]
        h_raw, _ = clock_tables(ex[idx]["c_raw"], site["ser"].index, sub.t0)
        y, ok = metrics.within_h(sub.T[up], sub.E[up], H)
        pr = metrics.cum_event_prob(h_raw[up], H)[ok]
        rows.append(dict(site=site["name"], reg=site["reg"], onset_n=int(ok.sum()),
                         bss_b3=metrics.bss(preds["B3"][mk][up][ok], y[ok], pr),
                         bss_b3n=metrics.bss(preds["B3N"][mk][up][ok], y[ok], pr)))
    res = pd.DataFrame(rows)
    st = stratify(dict(zip(res.site, res.reg))); res["stratum"] = res.site.map(st)
    summ = dict(n_sites=len(res), rounds=rounds, features=NAMES, by_stratum={})
    for nm, g in [("all", res)] + [(k, res[res.stratum == k]) for k in ("irregular", "regular")]:
        d = {}
        for c in ("bss_b3", "bss_b3n"):
            b = metrics.bootstrap_ci(g[c].tolist())
            d[c] = dict(n=len(g), median=float(g[c].median()), mean=b[0], ci=b[1:], share_ge_0_10=float((g[c] >= 0.10).mean()))
        c = metrics.bootstrap_ci((g.bss_b3n - g.bss_b3).tolist())
        d["b3n_minus_b3"] = dict(mean=c[0], ci=c[1:], share_sites_improved=float((g.bss_b3n > g.bss_b3).mean()))
        summ["by_stratum"][nm] = d
    res.to_csv(f"docs/results/{tag}_e11_sites.csv", index=False)
    json.dump(summ, open(f"docs/results/{tag}_e11_summary.json", "w"), indent=2)
    for nm, d in summ["by_stratum"].items():
        log(f"{tag} {nm}: n={d['bss_b3']['n']} median BSS B3 {d['bss_b3']['median']:.3f} -> B3N {d['bss_b3n']['median']:.3f}; "
            f"diff {d['b3n_minus_b3']['mean']:+.4f} CI [{d['b3n_minus_b3']['ci'][0]:+.4f}, {d['b3n_minus_b3']['ci'][1]:+.4f}]; "
            f"improved at {d['b3n_minus_b3']['share_sites_improved']:.0%} of sites")


if __name__ == "__main__":
    pkl, dev, tag = sys.argv[1:4]
    STR = int(os.environ.get("GRIDFAIL_STRIDE", "4")); TSTR = int(os.environ.get("GRIDFAIL_TEST_STRIDE", "4"))
    sites, start, end = load_sites(pkl, dev)
    log(f"{len(sites)} eligible sites"); attach_weather(sites, start, end)
    run(sites, tag, STR, TSTR)
