#!/usr/bin/env python3
"""E29 Stress-Exposure-Recovery (SER) model, a closed formula, fitted with a handful of numbers per site.  Usage: python experiments/e29_ser.py <bins.pkl> <devices.csv> <tag>

The formula (all quantities per 30-minute bin; A_j(t) = down_j(t) - own time-of-day mean):
  1. Stress:      S(t) = sum_j (b_j / s_j^2) A_j(t)  /  sum_j (b_j^2 / s_j^2)      [precision-weighted fleet reading; b_j = exposure of site j, s_j^2 = its own noise; leave-one-out for the target site]
                  b_j, s_j^2 fitted by alternating least squares on data before the graph cut-off (one-factor model A_j = b_j S + noise_j)
  2. Memory:      u(t) = fast average of S (half-life 3 h), v(t) = slow average of S (half-life 3 days); o_u, o_v = same two averages of the site's OWN anomaly; all read at t-2 (one extra bin of staleness)
  3. Forecast:    Yhat_i(t, H) = m_i(slot) + c_i0 + c_i1 u + c_i2 v + c_i3 o_u + c_i4 o_v     [m_i = site's time-of-day mean of Y]
                  c_i = c_pool + ridge(c_site - c_pool): each site's coefficients shrunk toward the fleet-wide ones
  4. Spread:      quantiles = Yhat + residual quantiles of the training period, by bins of Yhat
Compared: OWN (same formula without u, v), SER (full), SERH (control: stress series shifted 40-70 days), Q1 (boosting on own recency, E14 compact).
Protocol: DEV = first 3 test months (iterate here); FINAL = last 3 months, only with GRIDFAIL_FINAL=1, use once. Only sites whose test period starts after the graph cut-off (median cut-off) are scored.
Pass (fixed before running): SER beats OWN at irregular sites on DEV with CI above 0 and gain >= 0.01 in >= 2 of 3 sources, and SERH shows no gain.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("GRIDFAIL_ONLYUP", "1"); os.environ.setdefault("GRIDFAIL_COMPACT", "1")
import numpy as np, pandas as pd
import e14_e15 as E
from gridfail.regularity import stratify

FINAL = os.environ.get("GRIDFAIL_FINAL") == "1"; DEVBINS = 4380; LAM = float(os.environ.get("GRIDFAIL_LAM", "200"))
HL_FAST = float(os.environ.get("GRIDFAIL_HLF", "6")); HL_SLOW = float(os.environ.get("GRIDFAIL_HLS", "144"))   # half-lives in bins (3 h, 3 d)


def ewm(x, hl):
    return pd.Series(x).ewm(halflife=hl, ignore_na=True).mean().to_numpy()


def main():
    pkl, dev, tag = sys.argv[1:4]
    sites = E.load(pkl, dev); n = len(sites)
    strat = stratify({s["name"]: s["reg"] for s in sites})
    df = pd.read_pickle(pkl); fi = df.index; del df; T = len(fi)
    M = np.full((T, n), np.nan, np.float32); pos0 = []; cglob = []
    for j, s in enumerate(sites):
        p0 = fi.get_loc(s["ser"].index[0]); pos0.append(p0); cglob.append(p0 + s["cpos"])
        a = s["ser"].to_numpy(float); M[p0:p0 + len(a), j] = np.where(np.isnan(a), np.nan, (a == 0).astype(np.float32))
    ix = fi.tz_localize("UTC") if fi.tz is None else fi
    slot = (ix.tz_convert(E.TZ).hour * 2 + ix.tz_convert(E.TZ).minute // 30).to_numpy()
    cut_times = [s["ser"].index[s["cpos"]] for s in sites]; Tc = pd.Series(cut_times).sort_values().iloc[n // 2]; tc = int(fi.searchsorted(Tc)) - 96
    elig = np.array([t_ >= Tc for t_ in cut_times]); E.log(f"{tag}: {n} sites, {int(elig.sum())} scored (test after graph cut-off), weights fitted on {tc} bins")
    # anomalies: own time-of-day mean from each site's own training period
    A = np.full_like(M, np.nan)
    for j in range(n):
        tr = M[:cglob[j], j]; ok = ~np.isnan(tr); mu = np.zeros(48, np.float32)
        for q in range(48):
            m = ok & (slot[:cglob[j]] == q); mu[q] = tr[m].mean() if m.sum() > 5 else (tr[ok].mean() if ok.any() else 0)
        A[:, j] = M[:, j] - mu[slot]
    obs = ~np.isnan(A); A0 = np.nan_to_num(A, nan=0.0)
    # one-factor fit on bins before tc
    Ap = A[:tc]; ob = obs[:tc]
    S = np.nanmean(np.where(ob, Ap, np.nan), 1); S = np.nan_to_num(S)
    b = np.ones(n); s2 = np.ones(n)
    for it in range(6):
        for j in range(n):
            m = ob[:, j]
            if m.sum() < 500: b[j] = 0; s2[j] = 1; continue
            x = S[m]; y = Ap[m, j]; b[j] = np.cov(x, y)[0, 1] / max(x.var(), 1e-9); s2[j] = max((y - b[j] * x).var(), 1e-4)
        w = np.clip(b, 0, None) / s2; num = (np.nan_to_num(Ap) * w).sum(1); den = (ob * (np.clip(b, 0, None) * w)).sum(1)
        S = np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0)
    E.log(f"{tag}: factor fit: median exposure b {np.median(b[b > 0]):.3f}, share of sites with b>0 {np.mean(b > 0):.2f}")
    w = np.clip(b, 0, None) / s2; bw = np.clip(b, 0, None) * w
    NUM = (A0 * w).sum(1); DEN = (obs * bw).sum(1)
    def stress(j, shift=0):
        nu = NUM - A0[:, j] * w[j]; de = DEN - obs[:, j] * bw[j]
        s_ = np.where(de > 0.5 * np.median(DEN[DEN > 0]) * 0.1, nu / np.maximum(de, 1e-9), np.nan)
        if shift: s_ = np.roll(s_, shift)
        return s_
    rng = np.random.default_rng(1); res = {}
    for hname, H in E.HS.items():
        data = []
        for j, s in enumerate(sites):
            dd = E.samples(s, H); tg = dd["t"] + pos0[j] - 2
            sj = stress(j); sh = stress(j, int(rng.integers(40, 70)) * 48)
            u, v = ewm(sj, HL_FAST), ewm(sj, HL_SLOW); uh, vh = ewm(sh, HL_FAST), ewm(sh, HL_SLOW)
            ou, ov = ewm(A[:, j], HL_FAST), ewm(A[:, j], HL_SLOW)
            f = lambda z: np.nan_to_num(z[tg]).astype(np.float64)
            dd["own"] = np.stack([np.ones(len(tg)), f(ou), f(ov)], 1)
            dd["ser"] = np.hstack([dd["own"], np.stack([f(u), f(v)], 1)]); dd["serh"] = np.hstack([dd["own"], np.stack([f(uh), f(vh)], 1)])
            data.append(dd)
        tr = [dd["t"] + H <= s["cpos"] for dd, s in zip(data, sites)]
        tdev = [(dd["t"] >= s["cpos"]) & (dd["t"] < s["cpos"] + DEVBINS) for dd, s in zip(data, sites)]
        tfin = [dd["t"] >= s["cpos"] + DEVBINS for dd, s in zip(data, sites)]
        oks = [m.sum() >= 100 and elig[i] and sites[i]["name"] in strat.index for i, m in enumerate(tr)]
        # baseline m_i(slot): time-of-day mean of Y in training
        base = []
        for dd, m in zip(data, tr):
            sl_ = dd["cal"][:, 0].astype(int); y = dd["y"]; g = y[m].mean() if m.any() else 0.0
            tab = np.full(48, g)
            for q in range(48):
                k = m & (sl_ == q)
                if k.sum() >= 20: tab[q] = y[k].mean()
            base.append(tab[sl_])
        def fit(kind):
            X = [dd[kind][m] for dd, m in zip(data, tr)]; R = [dd["y"][m] - bs[m] for dd, m, bs in zip(data, tr, base)]
            Xa = np.vstack(X); Ra = np.concatenate(R); th = np.linalg.lstsq(Xa, Ra, rcond=None)[0]
            ths = []
            for x, r in zip(X, R):
                if len(r) < 50: ths.append(th); continue
                ths.append(th + np.linalg.solve(x.T @ x + LAM * np.eye(x.shape[1]), x.T @ (r - x @ th)))
            return th, ths
        fits = {k: fit(k) for k in ["own", "ser", "serh"]}
        u_hi = np.quantile(np.concatenate([dd["ser"][m][:, 3] for dd, m in zip(data, tr)]), 0.8)   # 'high-stress' = top 20% of regional fast stress in training
        def predict(kind, masks):
            return [np.clip(bs[m] + dd[kind][m] @ fits[kind][1][i], 0, 1) for i, (dd, m, bs) in enumerate(zip(data, masks, base))]
        # residual quantiles by bins of yhat (training, pooled)
        rq = {}
        for k in fits:
            yh = np.concatenate(predict(k, tr)); yy = np.concatenate([dd["y"][m] for dd, m in zip(data, tr)]); ed = np.quantile(yh, np.linspace(0, 1, 9)[1:-1]); bi = np.digitize(yh, ed)
            rq[k] = (ed, np.array([np.quantile((yy - yh)[bi == q], E.QS) if (bi == q).sum() > 50 else np.quantile(yy - yh, E.QS) for q in range(8)]))
        def quant(kind, yh):
            ed, tab = rq[kind]; return np.sort(np.clip(yh[:, None] + tab[np.digitize(yh, ed)], 0, 1), 1)
        sm = np.array([dd["y"][m].mean() if m.any() else np.nan for dd, m in zip(data, tr)]); keepc = [1, 2, 3]
        def stack(masks):
            X, Y, S_ = [], [], []
            for i, (dd, m) in enumerate(zip(data, masks)):
                X.append(np.hstack([dd["cal"][m], np.full((m.sum(), 1), sm[i], np.float32), dd["rec"][m][:, keepc]])); Y.append(dd["y"][m]); S_.append(np.full(m.sum(), i))
            return np.vstack(X), np.concatenate(Y), np.concatenate(S_)
        Xq, Yq, _ = stack(tr)
        gq = np.quantile(Yq, E.QS); tabs = []
        for dd, m in zip(data, tr):
            sl_ = dd["cal"][m][:, 0]; yy = dd["y"][m]; allq = np.quantile(yy, E.QS) if len(yy) else gq
            tabs.append((allq, {int(a): np.quantile(yy[sl_ == a], E.QS) for a in np.unique(sl_) if (sl_ == a).sum() >= 20}))
        for wn, wm in {"dev": tdev, **({"final": tfin} if FINAL else {})}.items():
            Xb, Yb, Sb = stack(wm); Pq1 = E.fit_predict(Xq, Yq, Xb)
            P = {k: np.concatenate(predict(k, wm)) for k in fits}
            Pc = np.vstack([np.stack([tabs[i][1].get(int(x), tabs[i][0]) for x in dd["cal"][m][:, 0]]) if m.any() else np.zeros((0, 5)) for i, (dd, m) in enumerate(zip(data, wm))])
            Q = {k: quant(k, P[k]) for k in fits}; Q["q1"] = Pq1
            Ub = np.concatenate([dd["ser"][m][:, 3] for dd, m in zip(data, wm)])
            rows = []
            for i, s in enumerate(sites):
                k = Sb == i
                if k.sum() < 50 or not oks[i]: continue
                lc = E.pinball(Yb[k], Pc[k]).mean(); L = {nm: E.pinball(Yb[k], q[k]).mean() for nm, q in Q.items()}
                inb = (Yb[k] >= Q["ser"][k][:, 0]) & (Yb[k] <= Q["ser"][k][:, 4]); hi = Ub[k] >= u_hi
                cov_all = inb.mean(); cov_hi = inb[hi].mean() if hi.sum() >= 20 else np.nan
                rows.append(dict(site=s["name"], stratum=strat[s["name"]], n=int(k.sum()), exposure=b[i], cov_all=cov_all, cov_hi=cov_hi, skill_own=1 - L["own"] / lc, skill_ser=1 - L["ser"] / lc, skill_q1=1 - L["q1"] / lc,
                                 gain_stress=(L["own"] - L["ser"]) / lc, gain_ctrl=(L["own"] - L["serh"]) / lc, gain_ser_q1=(L["q1"] - L["ser"]) / lc))
            out = pd.DataFrame(rows)
            if len(out) == 0: E.log(f"{tag} {wn} {hname}: nothing scored"); continue
            out.to_csv(f"docs/results/{tag}_e29_{wn}_{hname}_sites.csv", index=False); rg = np.random.default_rng(0)
            for st in ["irregular", "regular", "all"]:
                g = out if st == "all" else out[out.stratum == st]
                if len(g) < 3: continue
                def boot(c):
                    v = g[c].to_numpy(); bb = [np.median(rg.choice(v, len(v))) for _ in range(500)]
                    return float(np.median(v)), float(np.percentile(bb, 2.5)), float(np.percentile(bb, 97.5))
                a, g1, g2, g3, g4 = boot("skill_own"), boot("skill_ser"), boot("gain_stress"), boot("gain_ctrl"), boot("gain_ser_q1")
                E.log(f"{tag} {wn} {hname} {st} n={len(g)}: skill OWN {a[0]:+.3f} SER {g1[0]:+.3f} Q1 {boot('skill_q1')[0]:+.3f} | stress gain (SER-OWN) {g2[0]:+.4f} [{g2[1]:+.4f},{g2[2]:+.4f}] | shuffled control {g3[0]:+.4f} [{g3[1]:+.4f},{g3[2]:+.4f}] | SER-Q1 {g4[0]:+.4f} [{g4[1]:+.4f},{g4[2]:+.4f}] | 80% interval coverage all days {g['cov_all'].median():.2f}, high-stress days {g['cov_hi'].median():.2f}")


main()
