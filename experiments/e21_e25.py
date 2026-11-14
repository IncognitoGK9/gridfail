#!/usr/bin/env python3
"""E21 (hidden schedule) and E25 (co-failure map). Usage: python experiments/e21_e25.py <bins.pkl> <devices.csv> <tag>
Same protocol as E14: pooled boosting, train before each site's test cutoff, test after, origins where the site is up (GRIDFAIL_ONLYUP=1), target = fraction of next H down.
Does NOT import torch.
E21: does the same window on earlier days / weeks predict beyond recent load?  Q1 = calendar + recency (E14 compact).  Q3 = Q1 + load of the SAME window 1..7 days ago and 2..4 weeks ago.
     Pass: Q3-Q1 gain >= 0.01 with bootstrap CI above 0 at irregular sites, in 2 of 3 sources.
E25: do learned electrical neighbours help?  Graph = top-K sites whose outage pattern (after removing each site's own time-of-day pattern) correlates most, learned only on data before the earliest test cutoff.
     Features: neighbours' down share at bin t-2 and over bins t-8..t-2 (one extra bin of staleness).  Controls: K nearest sites by distance (D), random sites (R).
     Pass: G beats Q1 and beats D at irregular sites, CI above 0, gain >= 0.01, in 2 of 3 sources.
"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("GRIDFAIL_ONLYUP", "1")
import numpy as np, pandas as pd
import e14_e15 as E
from gridfail.regularity import stratify

K = int(os.environ.get("GRIDFAIL_K", "5"))
LAGS_D = [1, 2, 3, 4, 5, 6, 7]; LAGS_W = [14, 21, 28]


def window_frac(cd, cv, t, H, lag):
    a = t - lag; return ((cd[a + H] - cd[a]) / np.maximum(cv[a + H] - cv[a], 1)).astype(np.float32)


def build(sites, M, full_idx, nb_sets, H):
    """per-site sample dicts with extra features."""
    out = []
    for i, s in enumerate(sites):
        d, v, cd, cv, slot, dow, last, con = E.site_arrays(s)
        dd = E.samples(s, H)
        t = dd["t"]; ok = t >= 28 * 48;
        for k in ("t", "y", "cal", "rec"):
            dd[k] = dd[k][ok]
        t = dd["t"]
        lags = [window_frac(cd, cv, t, H, 48 * L) if 48 * L >= H else np.zeros(len(t), np.float32) for L in LAGS_D + LAGS_W]
        dd["lag"] = np.stack(lags, 1)
        pos0 = full_idx.get_loc(s["ser"].index[0])
        for nm, nbs in nb_sets.items():
            idx = nb_sets[nm][i]
            if len(idx) == 0:
                dd[nm] = np.zeros((len(t), 2), np.float32); continue
            sub = M[pos0:pos0 + len(d)][:, idx]
            sub = np.nan_to_num(sub, nan=0.0)
            c = np.concatenate([np.zeros((1, sub.shape[1])), np.cumsum(sub, 0)])
            f1 = sub[t - 2].mean(1); f6 = ((c[t - 1] - c[t - 7]) / 6.0).mean(1)
            dd[nm] = np.stack([f1, f6], 1).astype(np.float32)
        out.append(dd)
    return out


def main():
    pkl, dev, tag = sys.argv[1:4]
    sites = E.load(pkl, dev); E.log(f"{tag}: {len(sites)} sites")
    strat = stratify({s["name"]: s["reg"] for s in sites})
    df = pd.read_pickle(pkl); full_idx = df.index
    M = np.full((len(full_idx), len(sites)), np.nan, np.float32)
    for j, s in enumerate(sites):
        a = s["ser"].reindex(full_idx).to_numpy(float); M[:, j] = np.where(np.isnan(a), np.nan, (a == 0).astype(np.float32))
    del df
    # graph from data before the earliest test cutoff (minus 2 days)
    cut_times = [s["ser"].index[s["cpos"]] for s in sites]; Tc = pd.Series(cut_times).sort_values().iloc[len(cut_times) // 2]; tc = int(full_idx.searchsorted(Tc)) - 96
    elig = [t_ >= Tc for t_ in cut_times]; E.log(f'{sum(elig)} of {len(sites)} sites have their test period after the graph cut-off (E25 uses only these; E21 uses all)')
    E.log(f"graph learned on bins before {full_idx[tc]} ({tc} bins)")
    idx = full_idx[:tc]
    sl = ((idx.tz_localize("UTC") if idx.tz is None else idx).tz_convert(E.TZ)); slot = (sl.hour * 2 + sl.minute // 30).to_numpy()
    X = M[:tc].copy(); obs = ~np.isnan(X)
    for j in range(X.shape[1]):   # remove each site's own time-of-day pattern
        for q in range(48):
            m = (slot == q) & obs[:, j]
            if m.sum() > 10: X[m, j] -= X[m, j].mean()
    X = np.nan_to_num(X, nan=0.0); O = obs.astype(np.float32)
    n_ov = O.T @ O; num = X.T @ X; sq = (X ** 2).T @ O
    den = np.sqrt(sq * sq.T) + 1e-9; C = num / den; C[n_ov < 1500] = -1; np.fill_diagonal(C, -1)
    lat = pd.read_csv(dev, index_col=0).reindex([s["name"] for s in sites])[["lat", "lon"]].to_numpy(float)
    nbG, nbD, nbR = [], [], []
    rng = np.random.default_rng(0)
    for i in range(len(sites)):
        nbG.append(np.argsort(-C[i])[:K][C[i][np.argsort(-C[i])[:K]] > 0.02])
        dist = np.hypot(lat[:, 0] - lat[i, 0], (lat[:, 1] - lat[i, 1]) * np.cos(np.radians(lat[i, 0]))); dist[i] = np.inf; dist[np.isnan(dist)] = np.inf
        nbD.append(np.argsort(dist)[:K]); nbR.append(rng.choice([j for j in range(len(sites)) if j != i], min(K, len(sites) - 1), replace=False))
    top = np.array([C[i][nbG[i]].mean() if len(nbG[i]) else np.nan for i in range(len(sites))])
    E.log(f"graph: median mean-correlation of chosen neighbours {np.nanmedian(top):.3f}; sites with a neighbour {np.mean([len(x)>0 for x in nbG]):.2f}")
    km = []
    for i in range(len(sites)):
        if len(nbG[i]):
            km.append(np.median([np.hypot(lat[i, 0] - lat[j, 0], (lat[i, 1] - lat[j, 1]) * np.cos(np.radians(lat[i, 0]))) * 111 for j in nbG[i]]))
    E.log(f"graph neighbours are a median {np.nanmedian(km):.1f} km away")
    # lead-lag of onsets between linked pairs (bins before cutoff, +ve = neighbour first)
    asym = []
    for i in range(len(sites)):
        for j in nbG[i][:2]:
            a = np.nan_to_num(M[:tc, i]); b = np.nan_to_num(M[:tc, j])
            ai = np.diff(a) > 0; bi = np.diff(b) > 0
            sc = {L: float((ai[max(L, 0):len(ai) + min(L, 0)] & bi[max(-L, 0):len(bi) - max(L, 0)]).sum()) for L in (-2, -1, 1, 2)}
            if sum(sc.values()) >= 20: asym.append((sc[1] + sc[2] - sc[-1] - sc[-2]) / (sum(sc.values())))
    if asym: E.log(f"onset lead-lag: median asymmetry {np.median(asym):+.3f} over {len(asym)} linked pairs (0 = no direction; +1 = neighbour always first)")
    nbs = {"G": nbG, "D": nbD, "R": nbR}
    res = {}
    for hname, H in E.HS.items():
        data = build(sites, M, full_idx, nbs, H)
        tr = [dd["t"] + H <= s["cpos"] for dd, s in zip(data, sites)]; te = [dd["t"] >= s["cpos"] for dd, s in zip(data, sites)]
        sm = np.array([dd["y"][m].mean() if m.any() else np.nan for dd, m in zip(data, tr)])
        oks = [m.sum() >= 100 for m in tr]
        keepc = [j for j in range(7) if j not in (0, 4, 5, 6)]   # compact recency: 1d, 3d, 14d load
        def stack(masks, kind):
            Xs, Ys, Ss = [], [], []
            for i, (dd, m) in enumerate(zip(data, masks)):
                x = [dd["cal"][m], np.full((m.sum(), 1), sm[i], np.float32)]
                if kind != "Q0": x.append(dd["rec"][m][:, keepc])
                if kind == "Q3": x.append(dd["lag"][m])
                if kind in ("G", "D", "R"): x.append(dd[kind][m])
                Xs.append(np.hstack(x)); Ys.append(dd["y"][m]); Ss.append(np.full(m.sum(), i))
            return np.vstack(Xs), np.concatenate(Ys), np.concatenate(Ss)
        preds = {}
        for kind in ["Q0", "Q1", "Q3", "G", "D", "R"]:
            Xa, Ya, _ = stack(tr, kind); Xb, Yb, Sb = stack(te, kind)
            E.log(f"{tag} {hname} {kind}: train {len(Ya)} test {len(Yb)} features {Xa.shape[1]}")
            preds[kind] = E.fit_predict(Xa, Ya, Xb)
        # climatology by slot
        Pc = []
        gq = np.quantile(np.concatenate([dd["y"][m] for dd, m in zip(data, tr)]), E.QS)
        for i, (dd, m) in enumerate(zip(data, tr)):
            sl_ = dd["cal"][m][:, 0]; yy = dd["y"][m]; allq = np.quantile(yy, E.QS) if len(yy) else gq
            tab = {int(a): np.quantile(yy[sl_ == a], E.QS) if (sl_ == a).sum() >= 20 else allq for a in np.unique(sl_)}
            ts = dd["cal"][te[i]][:, 0]; Pc.append(np.stack([tab.get(int(x), allq) for x in ts]) if len(ts) else np.zeros((0, 5)))
        Pc = np.vstack(Pc)
        rows = []
        for i, s in enumerate(sites):
            k = Sb == i
            if k.sum() < 50 or s["name"] not in strat.index or not oks[i]:
                continue
            lc = E.pinball(Yb[k], Pc[k]).mean(); L = {n: E.pinball(Yb[k], p[k]).mean() for n, p in preds.items()}
            e25 = elig[i] and len(nbG[i]) > 0; nn = np.nan
            rows.append(dict(site=s["name"], stratum=strat[s["name"]], n=int(k.sum()), skill_Q1=1 - L["Q1"] / lc,
                             gain_Q3_Q1=(L["Q1"] - L["Q3"]) / lc, gain_G_Q1=(L["Q1"] - L["G"]) / lc if e25 else nn, gain_D_Q1=(L["Q1"] - L["D"]) / lc if e25 else nn,
                             gain_R_Q1=(L["Q1"] - L["R"]) / lc if e25 else nn, gain_G_D=(L["D"] - L["G"]) / lc if e25 else nn))
        out = pd.DataFrame(rows)
        if len(out) == 0:
            E.log(f"{tag} {hname}: no sites to score"); continue
        out.to_csv(f"docs/results/{tag}_e21e25_{hname}_sites.csv", index=False)
        rg = np.random.default_rng(0); summ = {}
        for st in ["irregular", "regular", "all"]:
            g = out if st == "all" else out[out.stratum == st]
            if len(g) < 3: continue
            def boot(col):
                v = g[col].dropna().to_numpy()
                if len(v) < 3: return [float('nan')] * 3
                b = [np.median(rg.choice(v, len(v))) for _ in range(500)]
                return [float(np.median(v)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
            summ[st] = {c: boot(c) for c in ["gain_Q3_Q1", "gain_G_Q1", "gain_D_Q1", "gain_R_Q1", "gain_G_D"]}; summ[st]["n"] = len(g)
            f = lambda c: f"{summ[st][c][0]:+.4f} [{summ[st][c][1]:+.4f},{summ[st][c][2]:+.4f}]"
            E.log(f"{tag} {hname} {st} n={len(g)}: E21 same-window-lags gain {f('gain_Q3_Q1')} | E25 graph {f('gain_G_Q1')} dist {f('gain_D_Q1')} random {f('gain_R_Q1')} graph-minus-dist {f('gain_G_D')}")
        res[hname] = summ
    json.dump(res, open(f"docs/results/{tag}_e21e25_summary.json", "w"), indent=1)


main()
