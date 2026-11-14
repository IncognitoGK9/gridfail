#!/usr/bin/env python3
"""E32 restoration wave: while a site is DOWN, how long will it stay down?  Usage: python experiments/e32_restore.py <bins.pkl> <devices.csv> <tag>
E14/E29 only scored origins where the site is up (ongoing outages were excluded as 'persistence'). The battery question is the other one: the lights are out now, how long?
Origins: bins where the site was down in the last bin (outage in progress), every 2nd bin.  Targets: restored within 2 h (4 bins), within 6 h (12 bins).
B0 = elapsed outage time + calendar + site mean.   S = B0 + fleet state: share of OTHER sites down now, at this outage's onset, and its change over 2 h / 6 h (fleet restoration wave).
H = same fleet features but fleet series shifted 40-70 days (control, must give no gain).
Protocol: train before site cutoff, DEV = first 3 test months.  Metric: Brier score per site; gain = (Brier_B0 - Brier_model) / Brier_B0, site medians, site bootstrap.
Pass (fixed before running): S beats B0 at irregular sites, bootstrap CI above 0, gain >= 0.02, in >= 2 of 3 sources at 2 h or 6 h, and H shows no gain.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import e14_e15 as E
from gridfail.regularity import stratify

DEVBINS = 4380; KS = {"2h": 4, "6h": 12}


def main():
    pkl, dev, tag = sys.argv[1:4]
    sites = E.load(pkl, dev); n = len(sites); strat = stratify({s["name"]: s["reg"] for s in sites})
    df = pd.read_pickle(pkl); fi = df.index; del df; T = len(fi)
    M = np.full((T, n), np.nan, np.float32); pos0 = []
    for j, s in enumerate(sites):
        p0 = fi.get_loc(s["ser"].index[0]); pos0.append(p0); a = s["ser"].to_numpy(float)
        M[p0:p0 + len(a), j] = np.where(np.isnan(a), np.nan, (a == 0).astype(np.float32))
    obs = ~np.isnan(M); M0 = np.nan_to_num(M); Dsum = M0.sum(1); Nobs = obs.sum(1).astype(np.float32)
    def fleet(j, shift=0):
        c = Nobs - obs[:, j]; f = np.where(c >= 5, (Dsum - M0[:, j]) / np.maximum(c, 1), np.nan).astype(np.float32)
        return np.roll(f, shift) if shift else f
    rng = np.random.default_rng(1); recs = []
    for j, s in enumerate(sites):
        d, v, cd, cv, slot, dow, last, con = E.site_arrays(s); nn = len(d); p0 = pos0[j]
        rl = np.zeros(nn, np.int32)
        for i in range(1, nn):
            rl[i] = rl[i - 1] + 1 if d[i] > 0 else 0
        f = fleet(j); fh = fleet(j, int(rng.integers(40, 70)) * 48)
        t = np.arange(672, nn - 12, 2); t = t[(d[t - 1] > 0) & (v[t - 1] > 0)]
        up = ((v > 0) & (d == 0)).astype(np.float32); cu = np.concatenate([[0], np.cumsum(up)])
        row = dict(site=j, t=t, el=rl[t - 1].astype(np.float32), slot=slot[t], dow=dow[t])
        for nm, ser in (("f", f), ("h", fh)):
            g = lambda idx: ser[np.clip(p0 + idx, 0, T - 1)]
            onset = t - rl[t - 1]
            row[nm] = np.stack([g(t - 1), g(onset), g(t - 1) - g(t - 5), g(t - 1) - g(t - 13)], 1).astype(np.float32)
        for nm, k in KS.items():
            okw = (cv[t + k] - cv[t]) >= 0.8 * k
            row["y" + nm] = ((cu[t + k] - cu[t]) > 0).astype(np.float32); row["ok" + nm] = okw
        recs.append(row)
    import lightgbm as lgb
    res = {}
    for nm, k in KS.items():
        masks = []
        for j, r in enumerate(recs):
            cpos = sites[j]["cpos"]; ok = r["ok" + nm]
            masks.append((ok & (r["t"] + k <= cpos), ok & (r["t"] >= cpos) & (r["t"] < cpos + DEVBINS)))
        sm = np.array([r["y" + nm][m[0]].mean() if m[0].any() else np.nan for r, m in zip(recs, masks)])
        def X(kind, which):
            xs, ys, ss = [], [], []
            for j, (r, m) in enumerate(zip(recs, masks)):
                mm = m[which]
                x = [r["el"][mm][:, None], np.log1p(r["el"][mm])[:, None], r["slot"][mm][:, None], r["dow"][mm][:, None], np.full((mm.sum(), 1), sm[j], np.float32)]
                if kind == "S": x.append(r["f"][mm])
                if kind == "H": x.append(r["h"][mm])
                xs.append(np.hstack(x)); ys.append(r["y" + nm][mm]); ss.append(np.full(mm.sum(), j))
            return np.vstack(xs), np.concatenate(ys), np.concatenate(ss)
        P = {}
        for kind in ["B0", "S", "H"]:
            Xa, Ya, _ = X(kind, 0); Xb, Yb, Sb = X(kind, 1)
            m = lgb.LGBMClassifier(n_estimators=200, num_leaves=15, learning_rate=0.05, min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.9, verbose=-1, n_jobs=2)
            m.fit(Xa, Ya); P[kind] = m.predict_proba(Xb)[:, 1]
            E.log(f"{tag} {nm} {kind}: train {len(Ya)} test {len(Yb)} base rate {Ya.mean():.3f}")
        rows = []
        for j in range(n):
            kk = Sb == j
            if kk.sum() < 30 or sites[j]["name"] not in strat.index: continue
            br = {q: np.mean((P[q][kk] - Yb[kk]) ** 2) for q in P}
            if br["B0"] <= 1e-9: continue
            rows.append(dict(site=sites[j]["name"], stratum=strat[sites[j]["name"]], n=int(kk.sum()), gain_S=(br["B0"] - br["S"]) / br["B0"], gain_H=(br["B0"] - br["H"]) / br["B0"]))
        out = pd.DataFrame(rows)
        if len(out) == 0: E.log(f"{tag} {nm}: nothing scored"); continue
        out.to_csv(f"docs/results/{tag}_e32_{nm}_sites.csv", index=False); rg = np.random.default_rng(0)
        auc = None
        try:
            from sklearn.metrics import roc_auc_score
            auc = (roc_auc_score(Yb, P["B0"]), roc_auc_score(Yb, P["S"]))
        except Exception:
            pass
        for st in ["irregular", "regular", "all"]:
            g = out if st == "all" else out[out.stratum == st]
            if len(g) < 3: continue
            def boot(c):
                v = g[c].to_numpy(); b = [np.median(rg.choice(v, len(v))) for _ in range(500)]
                return float(np.median(v)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
            a, h = boot("gain_S"), boot("gain_H")
            E.log(f"{tag} {nm} {st} n={len(g)}: fleet-state Brier gain {a[0]:+.4f} [{a[1]:+.4f},{a[2]:+.4f}] | shuffled control {h[0]:+.4f} [{h[1]:+.4f},{h[2]:+.4f}]" + (f" | pooled AUC B0 {auc[0]:.3f} -> S {auc[1]:.3f}" if auc and st == "all" else ""))


main()
