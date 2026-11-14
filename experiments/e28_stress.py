#!/usr/bin/env python3
"""E28 stress-exposure model.  Usage: python experiments/e28_stress.py <bins.pkl> <devices.csv> <tag>
Idea: outages share a hidden regional stress level S(t).  Y_i(next H) ~ mu_i + beta_i * S(t).  S is measured by the fleet (all OTHER sites) as the
down-share anomaly (down minus the site's own time-of-day mean learned in its training period), at several time scales, lagged one extra bin.
beta_i = slope of site i's anomaly on the fleet anomaly, learned in the site's training period.
Models: Q1 = calendar + site mean + compact recency (1d,3d,14d load).  QS = Q1 + fleet stress features + beta_i.  QH = QS but with the fleet series circularly shifted by 40-70 days (control: must give no gain).
Protocol: train before site cutoff; DEV = first 3 months of the test period (iterate here); FINAL = the last 3 months (only reported if GRIDFAIL_FINAL=1; use once).
Pass rule (fixed before running): QS beats Q1 at irregular sites on DEV, bootstrap CI above 0, gain >= 0.01, in >= 2 of 3 sources at 12 h or 24 h, and QH shows no gain.
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("GRIDFAIL_ONLYUP", "1"); os.environ.setdefault("GRIDFAIL_COMPACT", "1")
import numpy as np, pandas as pd
import e14_e15 as E
from gridfail.regularity import stratify

FINAL = os.environ.get("GRIDFAIL_FINAL") == "1"
DEVBINS = 4380   # about 3 months of 30-min bins
SCALES = [(2, 3), (3, 9), (9, 27), (27, 147), (147, 675)]   # windows ending at t-2: (start offset, end offset) in bins back from t, i.e. bins t-end .. t-start


def main():
    pkl, dev, tag = sys.argv[1:4]
    sites = E.load(pkl, dev); n = len(sites); E.log(f"{tag}: {n} sites")
    strat = stratify({s["name"]: s["reg"] for s in sites})
    df = pd.read_pickle(pkl); fi = df.index; del df
    T = len(fi)
    M = np.full((T, n), np.nan, np.float32); pos0 = []; cglob = []
    for j, s in enumerate(sites):
        p0 = fi.get_loc(s["ser"].index[0]); pos0.append(p0); cglob.append(p0 + s["cpos"])
        a = s["ser"].to_numpy(float); M[p0:p0 + len(a), j] = np.where(np.isnan(a), np.nan, (a == 0).astype(np.float32))
    ix = fi.tz_localize("UTC") if fi.tz is None else fi
    loc = ix.tz_convert(E.TZ); slot = (loc.hour * 2 + loc.minute // 30).to_numpy()
    A = np.full_like(M, np.nan)   # anomaly = down - own slot mean from own training period
    for j in range(n):
        tr = M[:cglob[j], j]; ok = ~np.isnan(tr); mu = np.zeros(48, np.float32)
        for q in range(48):
            m = ok & (slot[:cglob[j]] == q); mu[q] = tr[m].mean() if m.sum() > 5 else (tr[ok].mean() if ok.any() else 0)
        A[:, j] = M[:, j] - mu[slot]
    obs = ~np.isnan(A); A0 = np.nan_to_num(A, nan=0.0)
    Ssum = A0.sum(1); Nobs = obs.sum(1).astype(np.float32)
    Rsum = np.nansum(M, 1);
    # fleet series excluding site j (leave one out)
    def fleet(j, shift=0):
        s_ = Ssum - A0[:, j]; c_ = Nobs - obs[:, j]
        f = np.where(c_ >= 5, s_ / np.maximum(c_, 1), np.nan).astype(np.float32)
        r_ = Rsum - np.nan_to_num(M[:, j]); lv = np.where(c_ >= 5, r_ / np.maximum(c_, 1), np.nan).astype(np.float32)
        if shift: f = np.roll(f, shift); lv = np.roll(lv, shift)
        return f, lv
    def feats(f, lv, t):
        out = []
        for ser in (f, lv):
            z = np.nan_to_num(ser, nan=0.0); c = np.concatenate([[0], np.cumsum(z, dtype=np.float64)])
            k = np.concatenate([[0], np.cumsum(~np.isnan(ser), dtype=np.float64)])
            for a, b in SCALES:
                lo, hi = np.maximum(t - b, 0), np.maximum(t - a + 1, 0)
                cnt = k[hi] - k[lo]; out.append(np.where(cnt > 0, (c[hi] - c[lo]) / np.maximum(cnt, 1), np.nan))
        return np.stack(out, 1).astype(np.float32)
    rng = np.random.default_rng(1)
    res = {}
    for hname, H in E.HS.items():
        data = []; betas = []
        for j, s in enumerate(sites):
            dd = E.samples(s, H); p0 = pos0[j]; tg = dd["t"] + p0
            f, lv = fleet(j); sh = int(rng.integers(40, 70)) * 48; fh, lh = fleet(j, sh)
            dd["S"] = feats(f, lv, tg); dd["H"] = feats(fh, lh, tg)
            tr_ = np.arange(cglob[j] - 2880) if False else np.arange(0, cglob[j])
            fa = f[:cglob[j]]; sa = A[:cglob[j], j]; ok = ~np.isnan(fa) & ~np.isnan(sa)
            b = np.cov(fa[ok], sa[ok])[0, 1] / max(fa[ok].var(), 1e-9) if ok.sum() > 500 else np.nan
            r = np.corrcoef(fa[ok], sa[ok])[0, 1] if ok.sum() > 500 else np.nan
            dd["beta"] = np.full((len(tg), 2), [b, r], np.float32); data.append(dd)
        tr = [dd["t"] + H <= s["cpos"] for dd, s in zip(data, sites)]
        tdev = [(dd["t"] >= s["cpos"]) & (dd["t"] < s["cpos"] + DEVBINS) for dd, s in zip(data, sites)]
        tfin = [dd["t"] >= s["cpos"] + DEVBINS for dd, s in zip(data, sites)]
        sm = np.array([dd["y"][m].mean() if m.any() else np.nan for dd, m in zip(data, tr)]); oks = [m.sum() >= 100 for m in tr]
        keepc = [1, 2, 3]
        def stack(masks, kind):
            X, Y, S_ = [], [], []
            for i, (dd, m) in enumerate(zip(data, masks)):
                x = [dd["cal"][m], np.full((m.sum(), 1), sm[i], np.float32), dd["rec"][m][:, keepc]]
                if kind == "QS": x += [dd["S"][m], dd["beta"][m]]
                if kind == "QH": x += [dd["H"][m], dd["beta"][m]]
                X.append(np.hstack(x)); Y.append(dd["y"][m]); S_.append(np.full(m.sum(), i))
            return np.vstack(X), np.concatenate(Y), np.concatenate(S_)
        windows = {"dev": tdev, **({"final": tfin} if FINAL else {})}
        # climatology
        gq = np.quantile(np.concatenate([dd["y"][m] for dd, m in zip(data, tr)]), E.QS)
        tabs = []
        for dd, m in zip(data, tr):
            sl_ = dd["cal"][m][:, 0]; yy = dd["y"][m]; allq = np.quantile(yy, E.QS) if len(yy) else gq
            tabs.append((allq, {int(a): np.quantile(yy[sl_ == a], E.QS) for a in np.unique(sl_) if (sl_ == a).sum() >= 20}))
        models = {}
        for kind in ["Q1", "QS", "QH"]:
            Xa, Ya, _ = stack(tr, kind); E.log(f"{tag} {hname} {kind}: train {len(Ya)} features {Xa.shape[1]}")
            models[kind] = Xa, Ya
        for wn, wm in windows.items():
            preds = {}
            for kind in ["Q1", "QS", "QH"]:
                Xa, Ya = models[kind]; Xb, Yb, Sb = stack(wm, kind); preds[kind] = E.fit_predict(Xa, Ya, Xb)
            Pc = np.vstack([np.stack([tabs[i][1].get(int(x), tabs[i][0]) for x in dd["cal"][m][:, 0]]) if m.any() else np.zeros((0, 5)) for i, (dd, m) in enumerate(zip(data, wm))])
            rows = []
            for i, s in enumerate(sites):
                k = Sb == i
                if k.sum() < 50 or s["name"] not in strat.index or not oks[i] or np.isnan(data[i]["beta"][0, 0]):
                    continue
                lc = E.pinball(Yb[k], Pc[k]).mean(); L = {nm: E.pinball(Yb[k], p[k]).mean() for nm, p in preds.items()}
                rows.append(dict(site=s["name"], stratum=strat[s["name"]], n=int(k.sum()), beta=data[i]["beta"][0, 0], skill_Q1=1 - L["Q1"] / lc,
                                 gain_S=(L["Q1"] - L["QS"]) / lc, gain_H=(L["Q1"] - L["QH"]) / lc))
            out = pd.DataFrame(rows); out.to_csv(f"docs/results/{tag}_e28_{wn}_{hname}_sites.csv", index=False)
            rg = np.random.default_rng(0)
            for st in ["irregular", "regular", "all"]:
                g = out if st == "all" else out[out.stratum == st]
                if len(g) < 3: continue
                def boot(c):
                    v = g[c].to_numpy(); b = [np.median(rg.choice(v, len(v))) for _ in range(500)]
                    return float(np.median(v)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
                q, s_, h_ = boot("skill_Q1"), boot("gain_S"), boot("gain_H")
                E.log(f"{tag} {wn} {hname} {st} n={len(g)}: Q1 skill {q[0]:+.3f} | stress gain {s_[0]:+.4f} [{s_[1]:+.4f},{s_[2]:+.4f}] | shuffled-fleet control {h_[0]:+.4f} [{h_[1]:+.4f},{h_[2]:+.4f}]")


main()
