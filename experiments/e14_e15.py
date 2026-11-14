#!/usr/bin/env python3
"""E14 (aggregated outage load, 12 h and 24 h, quantile forecasts) and E15 (predictability limit).
Usage (project root):  python experiments/e14_e15.py <bins.pkl> <devices.csv> <tag>
Env: GRIDFAIL_TZ, GRIDFAIL_MAXSITES, GRIDFAIL_STRIDE (bins between origins, default 6), GRIDFAIL_STUB=1 (plumbing test, no boosting).
Does NOT import torch (LightGBM crashes after torch on the Mac, D49).
Protocol as before: train = before the site's 6-month test cutoff; test = after it. Features use bins strictly before the origin.
Target Y_H = fraction of the next H bins that are down (H = 24 bins = 12 h, 48 bins = 24 h), origins where >=80% of the target bins are observed.
Models (pinball loss at q = .1 .25 .5 .75 .9, pooled boosting across sites of the source):
  C   per-site climatology: empirical quantiles of Y by origin slot, training period
  Q0  boosting on calendar only (slot, weekday, site mean down fraction)
  Q1  Q0 + recent state: down fraction over last 12 h / 1 d / 3 d / 14 d, last-bin state, hours since last down bin, onsets in last 14 d
Skill = 1 - loss / loss_C per site; median over sites by regularity stratum; paired site bootstrap for Q1 - Q0 and Q0 - C.
Decision rule (fixed before the run): regime/recency is a result if Q1 beats Q0 at irregular sites with bootstrap CI above 0 in at least 2 of 3 sources at 12 h or 24 h and median skill gain >= 0.01.
"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np, pandas as pd

from gridfail.events import completeness_filter, outage_events
from gridfail.regularity import regularity_index, stratify
from gridfail.splits import temporal_cutoff

TZ = os.environ.get("GRIDFAIL_TZ", "Asia/Kolkata")
STRIDE = int(os.environ.get("GRIDFAIL_STRIDE", "6"))
STUB = os.environ.get("GRIDFAIL_STUB") == "1"
CALIB = os.environ.get("GRIDFAIL_CALIB") == "1"   # split-conformal shift per quantile fitted on the last 60 days before the test cutoff
COMPACT = os.environ.get("GRIDFAIL_COMPACT") == "1"   # auditable model: shallow monotone trees
DROP = {int(x) for x in os.environ.get("GRIDFAIL_DROP", "").split(",") if x != ""}   # ablation: rec columns 0 12h,1 1d,2 3d,3 14d,4 state,5 since-down,6 onsets
QS = np.array([.1, .25, .5, .75, .9])
HS = {"12h": 24, "24h": 48}
T0 = time.time()
def log(m): print(f"[{time.time()-T0:5.0f}s] {m}", flush=True)


def load(pkl, dev_csv):
    df = pd.read_pickle(pkl)
    sites = []
    for c in df.columns:
        ser = df[c].loc[df[c].first_valid_index():df[c].last_valid_index()] if df[c].notna().any() else None
        if ser is None:
            continue
        ser, _ = completeness_filter(ser)
        valid = ser.dropna()
        if len(valid) < 48 * 120:
            continue
        ser = ser[valid.index[0]:valid.index[-1]]
        cut = temporal_cutoff(ser, 6); cpos = int(ser.index.searchsorted(cut))
        if len(outage_events(ser.iloc[:cpos])) < 30 or len(outage_events(ser.iloc[cpos:])) < 10:
            continue
        sites.append(dict(name=str(c), ser=ser, cpos=cpos, reg=regularity_index(ser.iloc[:cpos])))
    del df
    mx = int(os.environ.get("GRIDFAIL_MAXSITES", "0"))
    if mx and len(sites) > mx:
        pick = sorted(np.random.default_rng(0).choice(len(sites), mx, replace=False)); sites = [sites[i] for i in pick]
    return sites


def site_arrays(s):
    a = s["ser"].to_numpy(float)
    d = (a == 0).astype(np.float32); v = (~np.isnan(a)).astype(np.float32)
    cd = np.concatenate([[0], np.cumsum(d, dtype=np.float64)]); cv = np.concatenate([[0], np.cumsum(v, dtype=np.float64)])
    idx = s["ser"].index
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    loc = idx.tz_convert(TZ)
    slot = (loc.hour * 2 + loc.minute // 30).to_numpy(); dow = loc.day_of_week.to_numpy()
    # last down bin index at or before i (for time since last down) and onsets
    last = np.where(d > 0, np.arange(len(d)), -10 ** 9); last = np.maximum.accumulate(last)
    on = np.concatenate([[0], ((d[1:] > 0) & (d[:-1] == 0)).astype(np.float64)]); con = np.concatenate([[0], np.cumsum(on)])
    return d, v, cd, cv, slot, dow, last, con


def samples(s, H):
    d, v, cd, cv, slot, dow, last, con = site_arrays(s)
    n = len(d); t = np.arange(672, n - H, STRIDE)
    tgt_v = cv[t + H] - cv[t]; keep = tgt_v >= 0.8 * H
    t = t[keep]
    if os.environ.get('GRIDFAIL_ONLYUP') == '1':   # origins where the site is up (last bin up): removes 'ongoing outage continues'
        t = t[d[t - 1] == 0]
    y = ((cd[t + H] - cd[t]) / np.maximum(cv[t + H] - cv[t], 1)).astype(np.float32)
    def fr(w):
        return ((cd[t] - cd[t - w]) / np.maximum(cv[t] - cv[t - w], 1)).astype(np.float32)
    f_cal = np.stack([slot[t], dow[t]], 1).astype(np.float32)
    f_rec = np.stack([fr(24), fr(48), fr(144), fr(672), d[t - 1], np.minimum((t - 1 - last[t - 1]) / 2.0, 336.0), (con[t] - con[t - 672])], 1).astype(np.float32)
    return dict(t=t, y=y, cal=f_cal, rec=f_rec)


def pinball(y, qpred):
    e = y[:, None] - qpred
    return np.mean(np.maximum(QS * e, (QS - 1) * e), 1)


def fit_predict(Xtr, ytr, Xte):
    """One quantile regressor per q; returns (len(Xte), 5)."""
    if STUB:
        out = np.tile(np.quantile(ytr, QS), (len(Xte), 1)); return out
    import lightgbm as lgb
    out = np.zeros((len(Xte), len(QS)))
    for j, q in enumerate(QS):
        kw = dict(n_estimators=200, num_leaves=31)
        if COMPACT and Xtr.shape[1] > 3:
            kw = dict(n_estimators=100, num_leaves=4)   # LightGBM forbids monotone constraints with the quantile objective
        m = lgb.LGBMRegressor(objective="quantile", alpha=float(q), learning_rate=0.05, min_child_samples=200, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.9, verbose=-1, n_jobs=4, **kw)
        m.fit(Xtr, ytr); out[:, j] = m.predict(Xte)
    return np.sort(out, 1)


def e14(sites, tag):
    strat = stratify({s["name"]: s["reg"] for s in sites})
    res = {}
    for hname, H in HS.items():
        data = [samples(s, H) for s in sites]
        tr, te, ca = [], [], []
        for i, (s, dd) in enumerate(zip(sites, data)):
            lim = s["cpos"] - (2880 if CALIB else 0)
            m_tr = dd["t"] + H <= lim; m_te = dd["t"] >= s["cpos"]; m_ca = (dd["t"] + H > lim) & (dd["t"] + H <= s["cpos"])
            tr.append(m_tr); te.append(m_te); ca.append(m_ca)
        sm = np.array([dd["y"][m].mean() if m.any() else np.nan for dd, m in zip(data, tr)])
        oks = [m.sum() >= 100 for m in tr]   # sites with too little training history (after the calibration block) are excluded
        gq = np.quantile(np.concatenate([dd["y"][m] for dd, m in zip(data, tr)]), QS)
        def stack(masks, kind):
            X, Y, S = [], [], []
            for i, (dd, m) in enumerate(zip(data, masks)):
                x = [dd["cal"][m], np.full((m.sum(), 1), sm[i], np.float32)]
                if kind == "Q1":
                    keepc = [j for j in range(dd["rec"].shape[1]) if j not in DROP]
                    x.append(dd["rec"][m][:, keepc])
                X.append(np.hstack(x)); Y.append(dd["y"][m]); S.append(np.full(m.sum(), i))
            return np.vstack(X), np.concatenate(Y), np.concatenate(S)
        # per-site climatology quantiles by slot
        Pc = []
        for i, (dd, m) in enumerate(zip(data, tr)):
            slots = dd["cal"][m][:, 0]; yy = dd["y"][m]; allq = np.quantile(yy, QS) if len(yy) else gq
            tab = {int(sl): np.quantile(yy[slots == sl], QS) if (slots == sl).sum() >= 20 else allq for sl in np.unique(slots)}
            ts = dd["cal"][te[i]][:, 0]
            Pc.append(np.stack([tab.get(int(x), allq) for x in ts]) if len(ts) else np.zeros((0, 5)))
        Pc = np.vstack(Pc)
        Pt = []
        for i, (dd, m) in enumerate(zip(data, tr)):
            x3 = dd["rec"][m][:, 2]; yy = dd["y"][m]
            if len(yy) < 20:
                Pt.append(np.tile(gq, (int(te[i].sum()), 1))); continue
            allq = np.quantile(yy, QS); edges = np.quantile(x3, [.2, .4, .6, .8])
            b = np.digitize(x3, edges); tab = {k: (np.quantile(yy[b == k], QS) if (b == k).sum() >= 20 else allq) for k in range(5)}
            bt = np.digitize(dd["rec"][te[i]][:, 2], edges)
            Pt.append(np.stack([tab[k] for k in bt]) if len(bt) else np.zeros((0, 5)))
        Pt = np.vstack(Pt)
        out = {}
        for kind in ["Q0", "Q1"]:
            Xa, Ya, _ = stack(tr, kind); Xb, Yb, Sb = stack(te, kind)
            log(f"{tag} {hname} {kind}: train {len(Ya)}, test {len(Yb)}, features {Xa.shape[1]}")
            if CALIB and kind == "Q1":
                Xc, Yc, _ = stack(ca, kind); pr = fit_predict(Xa, Ya, np.vstack([Xc, Xb])); pc, out[kind] = pr[:len(Xc)], pr[len(Xc):]
                sh = np.array([np.quantile(Yc - pc[:, j], QS[j]) for j in range(5)]); out["Q1c"] = np.sort(np.clip(out[kind] + sh, 0, 1), 1)
                log(f"{tag} {hname} conformal shifts per quantile {np.round(sh, 4)} (calibration n={len(Yc)})")
            else:
                out[kind] = fit_predict(Xa, Ya, Xb)
        out.setdefault("Q1c", out["Q1"])
        _, Yb, Sb = stack(te, "Q0")
        rows = []
        for i, s in enumerate(sites):
            k = Sb == i
            if k.sum() < 50 or s["name"] not in strat.index or not oks[i]:
                continue
            lc = pinball(Yb[k], Pc[k]).mean(); lt = pinball(Yb[k], Pt[k]).mean(); l0 = pinball(Yb[k], out["Q0"][k]).mean(); l1 = pinball(Yb[k], out["Q1"][k]).mean()
            cov = ((Yb[k] >= out["Q1"][k][:, 0]) & (Yb[k] <= out["Q1"][k][:, 4])).mean()
            covc = ((Yb[k] >= out["Q1c"][k][:, 0]) & (Yb[k] <= out["Q1c"][k][:, 4])).mean()
            def pq(pred, j):
                e = Yb[k] - pred[k][:, j]; return np.mean(np.maximum(QS[j] * e, (QS[j] - 1) * e))
            sk = {f"sk{int(QS[j]*100)}_{nm}": 1 - pq(P, j) / max(pq(Pc, j), 1e-12) for j in (3, 4) for nm, P in (("Q1", out["Q1"]), ("Q1c", out["Q1c"]))}
            l1c = pinball(Yb[k], out["Q1c"][k]).mean()
            rows.append(dict(site=s["name"], stratum=strat[s["name"]], n=int(k.sum()), loss_clim=lc, skill_Q0=1 - l0 / lc, skill_Q1=1 - l1 / lc, skill_T=1 - lt / lc,
                             gain_Q1_Q0=(l0 - l1) / lc, cov80=cov, cov80c=covc, skill_Q1c=1 - l1c / lc, **sk))
        df = pd.DataFrame(rows); df.to_csv(f"docs/results/{tag}_e14_{hname}_sites.csv", index=False)
        rng = np.random.default_rng(0); summ = {}
        for st in ["irregular", "regular", "all"]:
            g = df if st == "all" else df[df.stratum == st]
            if len(g) < 3:
                continue
            def boot(col):
                v = g[col].to_numpy(); b = [np.median(rng.choice(v, len(v))) for _ in range(500)]
                return [float(np.median(v)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
            summ[st] = dict(n=len(g), skill_T=boot("skill_T"), skill_Q0=boot("skill_Q0"), skill_Q1=boot("skill_Q1"), gain_Q1_Q0=boot("gain_Q1_Q0"), cov80=float(g.cov80.median()), cov80c=float(g.cov80c.median()), skill_Q1c=boot("skill_Q1c"), sk75_Q1=boot("sk75_Q1"), sk75_Q1c=boot("sk75_Q1c"), sk90_Q1=boot("sk90_Q1"), sk90_Q1c=boot("sk90_Q1c"))
            r = summ[st]
            log(f"{tag} {hname} {st} n={r['n']}: median skill vs clim T(3d-load table) {r['skill_T'][0]:+.3f} Q0 {r['skill_Q0'][0]:+.3f} Q1 {r['skill_Q1'][0]:+.3f} | Q1-Q0 {r['gain_Q1_Q0'][0]:+.4f} [{r['gain_Q1_Q0'][1]:+.4f},{r['gain_Q1_Q0'][2]:+.4f}] | 80% interval coverage {r['cov80']:.2f}" + (f" -> recal {r['cov80c']:.2f}; skill Q1c {r['skill_Q1c'][0]:+.3f}; reserve loss skill q75 {r['sk75_Q1'][0]:+.3f}->{r['sk75_Q1c'][0]:+.3f} [{r['sk75_Q1c'][1]:+.3f},{r['sk75_Q1c'][2]:+.3f}], q90 {r['sk90_Q1'][0]:+.3f}->{r['sk90_Q1c'][0]:+.3f} [{r['sk90_Q1c'][1]:+.3f},{r['sk90_Q1c'][2]:+.3f}]" if CALIB else ""))
        res[hname] = summ
    json.dump(res, open(f"docs/results/{tag}_e14_summary.json", "w"), indent=1)


# ---------------- E15 ----------------
def lz_entropy(seq: str) -> float:
    """Lempel-Ziv entropy-rate estimate in bits/symbol (Kontoyiannis; Song et al. 2010): n ln n / sum(L_i) with L_i the shortest new substring starting at i."""
    n = len(seq); tot = 0
    for i in range(1, n):
        l = 1
        while i + l <= n and seq[i:i + l] in seq[:i]:
            l += 1
        tot += l
    return (n * np.log2(n)) / max(tot, 1)


def fano_pi(S):
    """Max predictability for a binary alphabet: solve H2(pi) = S, pi in [0.5, 1]."""
    if S >= 1: return 0.5
    lo, hi = 0.5, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2; h = -(mid * np.log2(mid) + (1 - mid) * np.log2(1 - mid)) if 0 < mid < 1 else 0
        lo, hi = (mid, hi) if h > S else (lo, mid)
    return (lo + hi) / 2


def e15(sites, tag, block=12):
    strat = stratify({s["name"]: s["reg"] for s in sites}); rows = []
    for s in sites:
        if s["name"] not in strat.index:
            continue
        a = s["ser"].to_numpy(float); n = len(a) // block
        x = a[:n * block].reshape(n, block); ok = (~np.isnan(x)).mean(1) >= 0.8
        blk = np.where(ok, (np.nan_to_num(x, nan=1) == 0).any(1), np.nan)   # 1 = any outage in the 6 h block
        idx = s["ser"].index
        if idx.tz is None: idx = idx.tz_localize("UTC")
        slot = ((idx.tz_convert(TZ).hour.to_numpy()[:n * block:block]) // (block // 2)) % (48 // block)
        v = ~np.isnan(blk); b = blk[v].astype(int); sl = slot[v]; cut = int(s["cpos"] // block); ncut = int(v[:cut].sum())
        if len(b) < 400 or b.std() == 0:
            continue
        S = lz_entropy("".join(map(str, b))); pi = fano_pi(min(S, 1.0)); p1 = b.mean(); maj = max(p1, 1 - p1)
        # achieved accuracies on the test part, tables fit on the train part (next-block prediction)
        prev = np.concatenate([[0], b[:-1]]); tr = np.arange(len(b)) < ncut; te = ~tr
        def acc(keys):
            pred = np.zeros(len(b), int)
            for k in np.unique(keys):
                m_tr = tr & (keys == k); m_te = te & (keys == k)
                if m_tr.any(): pred[m_te] = int(b[m_tr].mean() > 0.5)
            return float((pred[te] == b[te]).mean())
        rows.append(dict(site=s["name"], stratum=strat[s["name"]], n_blocks=len(b), base_rate=float(p1), majority_acc=float((b[te] == int(b[tr].mean() > 0.5)).mean()),
                         slot_acc=acc(sl), persist_acc=float((prev[te] == b[te]).mean()), slot_prev_acc=acc(sl * 2 + prev), lz_entropy_bits=float(S), pi_max=float(pi)))
    df = pd.DataFrame(rows); df["best_achieved"] = df[["majority_acc", "slot_acc", "persist_acc", "slot_prev_acc"]].max(1)
    df["gap"] = df.pi_max - df.best_achieved; df.to_csv(f"docs/results/{tag}_e15_sites.csv", index=False)
    for st in ["irregular", "regular", "all"]:
        g = df if st == "all" else df[df.stratum == st]
        if len(g):
            log(f"{tag} E15 {st} n={len(g)} (6 h blocks, next-block any-outage): median base rate {g.base_rate.median():.2f}, majority {g.majority_acc.median():.3f}, slot {g.slot_acc.median():.3f}, "
                f"persistence {g.persist_acc.median():.3f}, slot+prev {g.slot_prev_acc.median():.3f} | LZ entropy {g.lz_entropy_bits.median():.3f} bits, limit Pi {g.pi_max.median():.3f}, gap limit-best {g.gap.median():+.3f}")
    json.dump({st: (df if st == "all" else df[df.stratum == st]).drop(columns=["site", "stratum"]).median().to_dict() for st in ["irregular", "regular", "all"]},
              open(f"docs/results/{tag}_e15_summary.json", "w"), indent=1)


if __name__ == "__main__":
    pkl, dev, tag = sys.argv[1:4]
    sites = load(pkl, dev); log(f"{tag}: {len(sites)} eligible sites")
    e15(sites, tag)
    e14(sites, tag)
