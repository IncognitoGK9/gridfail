#!/usr/bin/env python3
"""E12 (D52): does the site's own voltage (a physical early-warning signal) and/or live neighbour state improve outage-onset
prediction at irregular sites?  Same protocol as E6/E11.  Models (LightGBM, binary 'outage within h', up origins):
  B3 own history; B3N + neighbours (E11); B3V + voltage precursors; B3NV both.  Horizons from GRIDFAIL_HS (default 2,12 bins = 1 h, 6 h).
Voltage features, per origin, from the site's 30-min mean voltage in up bins, z-scored against the site's own trailing 7-day median/MAD:
z_now, z_min_1h, z_vol_3h (std), sag_6h (bins with z < -2 in last 6 h), drop (z minus mean of the 6 h before the last hour).
Usage: python experiments/e12_voltage.py <bins.pkl> <devices.csv> <volt.pkl> <tag>"""
import json, os, sys
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import os
import numpy as np, pandas as pd
import e6_e10 as E
import e11_spatial as N11
from e1_e3 import clock_tables
from e3b import log
from e5_weather import load_sites, attach_weather, samples, extras
from gridfail import metrics
from gridfail.regularity import stratify
from gridfail.survival.data import concat

VN = ["v_z_now", "v_z_min1h", "v_z_vol3h", "v_sag6h", "v_drop"]


def build_volt(V, sites, N):
    cols = [s["name"] for s in sites]
    gi = N["gi"]
    Vg = V.reindex(index=gi).reindex(columns=cols).astype("float64")
    vm = Vg.where(pd.DataFrame(N["down"] == 0, index=gi, columns=cols))
    med = vm.rolling(336, min_periods=96).median()
    sc = ((vm - med).abs().rolling(336, min_periods=96).median() * 1.4826).clip(lower=1.0)
    z = (vm - med) / sc
    f = [z, z.rolling(2, min_periods=1).min(), z.rolling(6, min_periods=3).std(),
         (z < -2).where(z.notna()).astype(float).rolling(6, min_periods=1).sum(),
         z - z.rolling(12, min_periods=3).mean().shift(2)]
    lag = int(os.environ.get('GRIDFAIL_VLAG', '0'))   # leakage control: use voltage features that are `lag` extra bins stale
    return np.stack([(x.shift(lag) if lag else x).to_numpy(np.float32) for x in f], 2)


def positions(N, sites, S):
    g = np.empty(len(S), int)
    for i in np.unique(S.site):
        m = S.site == i
        g[m] = N["gi"].get_indexer(sites[i]["ser"].index[S.t0[m]])
    return g


def run(sites, V, tag, STR, TSTR, hs):
    N = N11.build(sites); VF = build_volt(V, sites, N)
    log(f"voltage features built {VF.shape}; non-NaN share {np.isfinite(VF[..., 0]).mean():.2f}")
    S_tr = concat([samples(s, s["vpos"], dict(stride=STR, t_to=s["vpos"] - E.K)) for s in sites])
    S_va = concat([samples(s, s["vpos"], dict(stride=2, t_from=s["vpos"], t_to=s["cpos"] - E.K)) for s in sites])
    S_tr2 = concat([samples(s, s["cpos"], dict(stride=STR, t_to=s["cpos"] - E.K)) for s in sites])
    S_te = concat([samples(s, s["cpos"], dict(stride=TSTR, t_from=s["cpos"])) for s in sites])
    ex = extras(sites, "cpos")
    log(f"train {len(S_tr)}, validation {len(S_va)}, refit {len(S_tr2)}, test {len(S_te)}")
    kinds = ["B3", "B3N", "B3V", "B3NV"]
    def X(S, kind):
        x, y, m = E.design(S, "B3"); sub = S.subset(m); parts = [x]
        if "N" in kind[2:]:
            parts.append(N11.neigh_feats(N, sites, sub))
        if "V" in kind[2:]:
            parts.append(VF[positions(N, sites, sub), sub.site])
        return np.hstack(parts).astype(np.float32), y, m
    all_rows, summ = [], {}
    for h in hs:
        E.H = h
        rounds = {}
        for k in kinds:
            a, ya, _ = X(S_tr, k); b, yb, _ = X(S_va, k)
            rounds[k] = E.fit_gbm(a, ya, b, yb); log(f"h={h}: {k} {rounds[k]} rounds, {a.shape[1]} features")
        preds = {}
        for k in kinds:
            a, ya, _ = X(S_tr2, k); spec = E.final_gbm(a, ya, rounds[k])
            x, _, mm = X(S_te, k)
            p = np.full(len(S_te), np.nan); p[mm] = E.predict_gbm(spec, x); preds[k] = p
        rows, store = [], []
        for idx in np.unique(S_te.site):
            mk = S_te.site == idx; sub = S_te.subset(mk); up, dn = sub.state == 0, sub.state == 1
            if up.sum() < 200 or dn.sum() < 20:
                continue
            site = sites[idx]
            h_raw, _ = clock_tables(ex[idx]["c_raw"], site["ser"].index, sub.t0)
            y, ok = metrics.within_h(sub.T[up], sub.E[up], h)
            pr = metrics.cum_event_prob(h_raw[up], h)[ok]
            store.append(dict(site=np.full(int(ok.sum()), idx), t0=sub.t0[up][ok], y=y[ok], clim=pr, reg=np.full(int(ok.sum()), site["reg"]),
                              **{k: preds[k][mk][up][ok] for k in kinds}))
            row = dict(site=site["name"], reg=site["reg"], h=h, onset_n=int(ok.sum()), events=int(y[ok].sum()))
            for k in kinds:
                row[f"bss_{k.lower()}"] = metrics.bss(preds[k][mk][up][ok], y[ok], pr)
            rows.append(row)
        np.savez_compressed(f"data/derived/{tag}_e12_preds_h{h}.npz", names=np.array([x["name"] for x in sites]),
                            **{k: np.concatenate([d[k] for d in store]) for k in store[0]})
        res = pd.DataFrame(rows)
        st = stratify(dict(zip(res.site, res.reg))); res["stratum"] = res.site.map(st)
        all_rows.append(res)
        for nm, g in [("all", res)] + [(q, res[res.stratum == q]) for q in ("irregular", "regular")]:
            d = {k: dict(median=float(g[f"bss_{k.lower()}"].median()), share_ge_0_10=float((g[f"bss_{k.lower()}"] >= .10).mean())) for k in kinds}
            for k in kinds[1:]:
                c = metrics.bootstrap_ci((g[f"bss_{k.lower()}"] - g.bss_b3).tolist())
                d[f"{k}_minus_B3"] = dict(mean=c[0], ci=c[1:], share_improved=float((g[f"bss_{k.lower()}"] > g.bss_b3).mean()))
            summ[f"h{h}/{nm}"] = dict(n=len(g), **d)
            log(f"{tag} h={h/2:g}h {nm} n={len(g)}: median BSS " + " ".join(f"{k} {d[k]['median']:.3f}" for k in kinds) + " | gain vs B3 " +
                " ".join(f"{k} {d[k+'_minus_B3']['mean']:+.4f} [{d[k+'_minus_B3']['ci'][0]:+.4f},{d[k+'_minus_B3']['ci'][1]:+.4f}]" for k in kinds[1:]))
    pd.concat(all_rows).to_csv(f"docs/results/{tag}_e12_sites.csv", index=False)
    json.dump(summ, open(f"docs/results/{tag}_e12_summary.json", "w"), indent=2)


if __name__ == "__main__":
    pkl, dev, volt, tag = sys.argv[1:5]
    STR = int(os.environ.get("GRIDFAIL_STRIDE", "4")); TSTR = int(os.environ.get("GRIDFAIL_TEST_STRIDE", "4"))
    hs = [int(x) for x in os.environ.get("GRIDFAIL_HS", "2,12").split(",")]
    sites, start, end = load_sites(pkl, dev)
    log(f"{len(sites)} eligible sites"); attach_weather(sites, start, end)
    run(sites, pd.read_pickle(volt), tag, STR, TSTR, hs)
