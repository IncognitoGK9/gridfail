#!/usr/bin/env python3
"""E30 COLD START: can a brand-new site borrow its forecast from the fleet?   Usage: python experiments/e30_coldstart.py <bins.pkl> <devices.csv> <tag>

Question. A new sensor is switched on today. It has no history. How good is its 12 h / 24 h outage-load forecast on day 1, day 3, day 7, day 14 ... and how soon does it match
a site that has months of history?  (Product: "works on day one".)
Setup. Leave-sites-out: sites are split into 4 folds. For each fold, every model is trained ONLY on the other sites (before their test cut-off). The held-out site
is treated as born at its own test cut-off (age 0); it is scored for its first 90 days, with features that may use ONLY data after its birth. Its own earlier history is never used
(except by FULL, the old-site reference). Target: share of the next H bins down (H 12 h / 24 h), origins where the site is up, as in E14. Pinball loss at q = .1 .25 .5 .75 .9.
Models.
  OWNAGE  best no-fleet new-site rule: the site's own quantiles of past outcomes (by 4-hour band if >=15 samples, else all hours, else the fleet-wide quantiles when it has <15)
  F0      fleet boosting, calendar only (hour, weekday). Same for every new site. Day-one model with no site information.
  F1      F0 + mean outage level of the 5 nearest fleet sites (needs location only, so also day one).
  COLD    F1 + the site's own history since birth (age, down share so far, last 12 h / 1 d / 3 d / 14 d, hours since last down, outages per day, down share at this hour on earlier days).
          Trained on simulated births of the fleet sites, so it learns how much to trust a short history.
  COLDS   control: COLD with the neighbour column shuffled among held-out sites (tells how much of COLD comes from borrowing neighbours).
  FULL    reference for an OLD site: pooled boosting with full history (site mean, 12 h .. 14 d recency), leave-sites-out. Not available to a new site.
  C       reference loss: the site's own per-hour climatology from its full training history (same as E14). Skill = 1 - loss / loss_C.
Age buckets: 0-1 d, 1-3 d, 3-7 d, 7-14 d, 14-30 d, 30-60 d, 60-90 d.
PASS RULE (fixed before any run, recorded in D76):
  P1  at irregular held-out sites, ages 1-14 d pooled, COLD beats OWNAGE by median skill gain >= 0.02 with site-bootstrap 95% CI above 0, at 12 h or 24 h, in BOTH real sources (SL, UP).
  P2  at the same sites, COLD median skill is within 0.02 of FULL by an age of 14 d or less (same horizon, both sources).
  Both P1 and P2 are needed for 'a new site can borrow its forecast from the fleet'. Accra is not run (pickle too large to stage); stated plainly in the log.
Synthetic validation (before any real run): null gives COLD-OWNAGE ~ 0; planted shared daily shapes (arch) and shared district rates (cov) are recovered, with dose response.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("GRIDFAIL_ONLYUP", "1")
import numpy as np, pandas as pd
import e14_e15 as E
from gridfail.regularity import stratify

H_ = E.HS; QS = E.QS; AGEMAX = 4320; EDGES = [1, 48, 144, 336, 672, 1440, 2880, 4320]; BN = ["0-1d", "1-3d", "3-7d", "7-14d", "14-30d", "30-60d", "60-90d"]
NF = int(os.environ.get("GRIDFAIL_FOLDS", "4")); NBIRTH = int(os.environ.get("GRIDFAIL_BIRTHS", "4")); K_NBR = 5
COLS = ["slot", "dow", "nbr_mean", "nbr_km", "age_d", "mean_sf", "fr12h", "fr1d", "fr3d", "fr14d", "since_h", "has_down", "ons_pd", "slot_hist"]
IC0, IC1 = [0, 1], [0, 1, 2, 3]


class Site:
    def __init__(self, s):
        self.name, self.cpos, self.reg, self.ser = s["name"], s["cpos"], s["reg"], s["ser"]
        self.d, self.v, self.cd, self.cv, self.slot, self.dow, self.last, self.con = E.site_arrays(s); self.n = len(self.d)
        self.P = []; self.cdq = []; self.cvq = []
        for q in range(48):
            p = np.where(self.slot == q)[0]; self.P.append(p)
            self.cdq.append(np.concatenate([[0], np.cumsum(self.d[p])])); self.cvq.append(np.concatenate([[0], np.cumsum(self.v[p])]))
        self.mean_train = self.cd[self.cpos] / max(self.cv[self.cpos], 1)

    def y(self, t, H):
        return ((self.cd[t + H] - self.cd[t]) / np.maximum(self.cv[t + H] - self.cv[t], 1)).astype(np.float32)

    def ok(self, t, H):
        return (t >= 1) & (t + H <= self.n) & (self.d[np.maximum(t - 1, 0)] == 0) & ((self.cv[np.minimum(t + H, self.n)] - self.cv[t]) >= 0.8 * H)

    def slot_hist(self, t, b):
        ds = np.zeros(len(t)); vs = np.zeros(len(t)); st = self.slot[t]
        for q in range(48):
            sel = st == q
            if not sel.any(): continue
            for off in (-1, 0, 1):
                qq = (q + off) % 48; lo = np.searchsorted(self.P[qq], b[sel]); hi = np.searchsorted(self.P[qq], t[sel])
                ds[sel] += self.cdq[qq][hi] - self.cdq[qq][lo]; vs[sel] += self.cvq[qq][hi] - self.cvq[qq][lo]
        return np.where(vs >= 3, ds / np.maximum(vs, 1), np.nan)

    def cold(self, t, b, nbr):
        age = t - b; nobs = self.cv[t] - self.cv[b]
        def fr(w):
            lo = np.maximum(b, t - w); m = self.cv[t] - self.cv[lo]
            return np.where(m >= 6, (self.cd[t] - self.cd[lo]) / np.maximum(m, 1), np.nan)
        ld = self.last[t - 1]; has = ld >= b
        X = np.stack([self.slot[t], self.dow[t], np.full(len(t), nbr[0]), np.full(len(t), nbr[1]), age / 48.0,
                      np.where(nobs >= 12, (self.cd[t] - self.cd[b]) / np.maximum(nobs, 1), np.nan), fr(24), fr(48), fr(144), fr(672),
                      np.where(has, (t - 1 - ld) / 2.0, age / 2.0), has.astype(float), (self.con[t] - self.con[b]) / np.maximum(age / 48.0, 0.5), self.slot_hist(t, b)], 1)
        return X.astype(np.float32)

    def full(self, t):
        def fr(w): return (self.cd[t] - self.cd[t - w]) / np.maximum(self.cv[t] - self.cv[t - w], 1)
        return np.stack([self.slot[t], self.dow[t], np.full(len(t), self.mean_train), fr(24), fr(48), fr(144), fr(672),
                         np.minimum((t - 1 - self.last[t - 1]) / 2.0, 336.0), self.con[t] - self.con[t - 672]], 1).astype(np.float32)


def qfit(X, y, Xte):
    import lightgbm as lgb
    out = np.zeros((len(Xte), len(QS)))
    for j, q in enumerate(QS):
        m = lgb.LGBMRegressor(objective="quantile", alpha=float(q), n_estimators=120, num_leaves=8, learning_rate=0.06, min_child_samples=150, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.9, verbose=-1, n_jobs=2)
        m.fit(X, y); out[:, j] = m.predict(Xte)
    return np.sort(np.clip(out, 0, 1), 1)


def km(la, lo, la2, lo2):
    p = np.pi / 180; a = np.sin((la2 - la) * p / 2) ** 2 + np.cos(la * p) * np.cos(la2 * p) * np.sin((lo2 - lo) * p / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(a))


def main():
    pkl, dev, tag = sys.argv[1:4]; rng = np.random.default_rng(7)
    raw = E.load(pkl, dev); sites = [Site(s) for s in raw]; n = len(sites); strat = stratify({s.name: s.reg for s in sites})
    dv = pd.read_csv(dev, index_col=0); xy = np.array([[dv.loc[s.name, "lat"], dv.loc[s.name, "lon"]] if s.name in dv.index else [np.nan, np.nan] for s in sites], float)
    E.log(f"{tag}: {n} sites ({int((strat == 'irregular').sum())} irregular, {int((strat == 'regular').sum())} regular), {NF} folds, {NBIRTH} births per training site")
    fold = rng.permutation(n) % NF
    rows = {H: [] for H in H_.values()}
    for f in range(NF):
        te = [i for i in range(n) if fold[i] == f]; tr = [i for i in range(n) if fold[i] != f]
        def nbr(i, pool):
            pool = [k for k in pool if k != i and not np.isnan(xy[k, 0])]
            if np.isnan(xy[i, 0]) or not pool: return (np.nan, np.nan)
            dd = np.array([km(xy[i, 0], xy[i, 1], xy[k, 0], xy[k, 1]) for k in pool]); o = np.argsort(dd)[:K_NBR]
            return (float(np.mean([sites[pool[k]].mean_train for k in o])), float(dd[o].mean()))
        nb = {i: nbr(i, tr) for i in range(n)}
        for hname, H in H_.items():
            # ---- training rows from fleet sites
            Xc, Yc, Xf, Yf = [], [], [], []
            for i in tr:
                s = sites[i]; hi = s.cpos - H
                if hi < 800: continue
                for _ in range(NBIRTH):
                    b = int(rng.integers(100, max(101, hi - AGEMAX))); ages = np.unique(np.exp(rng.uniform(0, np.log(AGEMAX), 900)).astype(int))
                    t = b + ages; t = t[t <= hi]; t = t[s.ok(t, H)]
                    if len(t) < 20: continue
                    Xc.append(s.cold(t, np.full(len(t), b), nb[i])); Yc.append(s.y(t, H))
                t = np.arange(672, hi, 6); t = t[s.ok(t, H)]
                if len(t): Xf.append(s.full(t)); Yf.append(s.y(t, H))
            Xc, Yc, Xf, Yf = np.vstack(Xc), np.concatenate(Yc), np.vstack(Xf), np.concatenate(Yf)
            fleetq = np.quantile(Yc, QS)
            # ---- held-out rows
            Te = []
            for i in te:
                s = sites[i]
                if s.name not in strat.index: continue
                t = np.arange(s.cpos + 1, min(s.cpos + AGEMAX, s.n - H), 2); t = t[s.ok(t, H)]
                if len(t) < 200: continue
                b = np.full(len(t), s.cpos); Te.append((i, t, s.cold(t, b, nb[i]), s.full(t), s.y(t, H)))
            if not Te: continue
            Xe = np.vstack([x[2] for x in Te]); Xfe = np.vstack([x[3] for x in Te]); Xs = Xe.copy()
            Xs[:, 2:4] = Xs[rng.permutation(len(Xs))][:, 2:4]   # shuffle neighbour columns (control)
            P = {"F0": qfit(Xc[:, IC0], Yc, Xe[:, IC0]), "F1": qfit(Xc[:, IC1], Yc, Xe[:, IC1])}
            mc = None
            P["COLD"] = qfit(Xc, Yc, np.vstack([Xe, Xs])); P["COLDS"] = P["COLD"][len(Xe):]; P["COLD"] = P["COLD"][:len(Xe)]
            P["FULL"] = qfit(Xf, Yf, Xfe)
            E.log(f"{tag} fold {f + 1}/{NF} {hname}: train rows cold {len(Yc)}, full {len(Yf)}; held-out sites {len(Te)}, rows {len(Xe)}")
            o = 0
            for (i, t, xe, xfe, y) in Te:
                s = sites[i]; m = len(t); sl_ = slice(o, o + m); o += m; age = t - s.cpos
                # C: own per-hour climatology from the full training history
                tt = np.arange(672, s.cpos - H); tt = tt[s.ok(tt, H)]; yy = s.y(tt, H); sl0 = s.slot[tt]; allq = np.quantile(yy, QS)
                tab = {q: np.quantile(yy[sl0 == q], QS) if (sl0 == q).sum() >= 20 else allq for q in range(48)}; PC = np.stack([tab[q] for q in s.slot[t]])
                # OWNAGE: own past outcomes only (origins from birth, finished before the origin's bucket starts)
                PO = np.zeros((m, 5))
                for k in range(len(BN)):
                    bm = (age >= EDGES[k]) & (age < EDGES[k + 1])
                    if not bm.any(): continue
                    hi_t = s.cpos + EDGES[k] - H; ot = np.arange(s.cpos + 1, hi_t, 2) if hi_t > s.cpos + 1 else np.array([], int)
                    ot = ot[s.ok(ot, H)] if len(ot) else ot; oy = s.y(ot, H) if len(ot) else np.array([]); ob = (s.slot[ot] // 8) if len(ot) else np.array([])
                    oq = np.quantile(oy, QS) if len(oy) >= 15 else fleetq
                    bq = {q: (np.quantile(oy[ob == q], QS) if (ob == q).sum() >= 15 else oq) for q in range(6)}
                    for q in range(6):
                        mm = bm & ((s.slot[t] // 8) == q); PO[mm] = bq[q]
                for nm, Pm in (("C", PC), ("OWN", PO), ("F0", P["F0"][sl_]), ("F1", P["F1"][sl_]), ("COLD", P["COLD"][sl_]), ("COLDS", P["COLDS"][sl_]), ("FULL", P["FULL"][sl_])):
                    pass
                L = {nm: E.pinball(y, Pm) for nm, Pm in (("C", PC), ("OWN", PO), ("F0", P["F0"][sl_]), ("F1", P["F1"][sl_]), ("COLD", P["COLD"][sl_]), ("COLDS", P["COLDS"][sl_]), ("FULL", P["FULL"][sl_]))}
                groups = [(BN[k], (age >= EDGES[k]) & (age < EDGES[k + 1])) for k in range(len(BN))] + [("1-14d", (age >= 48) & (age < 672)), ("all90", age >= 1)]
                for gn, gm in groups:
                    if gm.sum() < 20: continue
                    lc = L["C"][gm].mean()
                    rows[H].append(dict(site=s.name, stratum=strat[s.name], bucket=gn, n=int(gm.sum()), loss_C=lc, **{f"sk_{nm}": 1 - L[nm][gm].mean() / lc for nm in L if nm != "C"}))
    rg = np.random.default_rng(0); allout = {}
    for hname, H in H_.items():
        df = pd.DataFrame(rows[H]); df.to_csv(f"docs/results/{tag}_e30_{hname}_sites.csv", index=False); allout[hname] = df
        for st in ["irregular", "regular"]:
            for bk in BN + ["1-14d", "all90"]:
                g = df[(df.stratum == st) & (df.bucket == bk)]
                if len(g) < 3: continue
                def boot(v):
                    v = np.asarray(v); b = [np.median(rg.choice(v, len(v))) for _ in range(500)]
                    return float(np.median(v)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
                a, o = boot(g.sk_COLD - g.sk_OWN), boot(g.sk_COLD - g.sk_FULL)
                E.log(f"{tag} {hname} {st} {bk} n={len(g)}: skill OWNAGE {g.sk_OWN.median():+.3f} F0 {g.sk_F0.median():+.3f} F1 {g.sk_F1.median():+.3f} COLD {g.sk_COLD.median():+.3f} FULL {g.sk_FULL.median():+.3f} | "
                      f"COLD-OWNAGE {a[0]:+.4f} [{a[1]:+.4f},{a[2]:+.4f}] | COLD-FULL {o[0]:+.4f} | neighbours (COLD-COLDS) {np.median(g.sk_COLD - g.sk_COLDS):+.4f} | F1-F0 {np.median(g.sk_F1 - g.sk_F0):+.4f}")


main()
