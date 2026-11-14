"""E13: decision-focused evaluation from saved E12 per-origin predictions.
Usage: python e13_decision.py <tag> <h>   (run in project root)
Outputs docs/results/<tag>_e13_h<h>.json and prints a table.
Metrics per stratum (regular / irregular) and per model (clim, B3, B3V, B3NV):
 - lift and precision at top 1/5/10% of origins by predicted risk
 - relative economic value (Richardson) at cost/loss ratios, vs climatology
 - risk-coverage: Brier skill vs clim on the most confident (highest-risk-spread) origins
 Bootstrap over sites (200 resamples) for CI of B3V-B3 differences.
"""
import sys, json
import numpy as np, pandas as pd

tag, h = sys.argv[1], int(sys.argv[2])
hh = h  # h in bins (2 or 12)
d = np.load(f"data/derived/{tag}_e12_preds_h{hh}.npz", allow_pickle=True)
names = d["names"]
site = d["site"]; y = d["y"]; clim = d["clim"]
models = {"clim": clim, "B3": d["B3"], "B3V": d["B3V"], "B3NV": d["B3NV"]}
sc = pd.read_csv(f"docs/results/{tag}_e12_sites.csv")
sc = sc[sc.h == hh].set_index("site")["stratum"]
strat_of = np.array([sc.get(n, "na") for n in names])[site]

CL = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5]
ALERT = [0.01, 0.05, 0.10]


def lift_prec(p, y, frac):
    k = max(1, int(len(p) * frac))
    idx = np.argpartition(-p, k - 1)[:k]
    prec = y[idx].mean()
    return prec / max(y.mean(), 1e-12), prec


def value(p, y, clim_p, alpha):
    """Relative economic value: alert if p>alpha. expense per origin (cost C=alpha, loss L=1).
    V = (E_clim - E_fc) / (E_clim - E_perfect), E_clim = min(alpha, base rate)."""
    s = y.mean()
    a = p > alpha
    hit = (a & (y > 0.5)).mean(); fa = (a & (y < 0.5)).mean(); miss = ((~a) & (y > 0.5)).mean()
    e_fc = alpha * (hit + fa) + miss
    e_cl = min(alpha, s)
    e_pf = alpha * s
    return (e_cl - e_fc) / (e_cl - e_pf) if e_cl > e_pf else np.nan


def brier(p, y):
    return np.mean((p - y) ** 2)


def evaluate(mask):
    out = {}
    yy = y[mask]
    out["n"] = int(mask.sum()); out["base_rate"] = float(yy.mean())
    for m, p in models.items():
        p = p[mask]
        r = {"brier": float(brier(p, yy))}
        for f in ALERT:
            l, pr = lift_prec(p, yy, f)
            r[f"lift@{int(f*100)}%"] = float(l); r[f"prec@{int(f*100)}%"] = float(pr)
        for a in CL:
            r[f"value@{a}"] = float(value(p, yy, clim[mask], a))
        out[m] = r
    # risk-coverage: restrict to origins where B3V deviates most from clim (confident), by quantile
    dev = np.abs(models["B3V"][mask] - clim[mask])
    rc = {}
    for q in [1.0, 0.5, 0.2, 0.1, 0.05]:
        thr = np.quantile(dev, 1 - q); sel = dev >= thr
        bc = brier(clim[mask][sel], yy[sel])
        rc[str(q)] = {m: float(1 - brier(models[m][mask][sel], yy[sel]) / bc) for m in ["B3", "B3V", "B3NV"]}
    out["risk_coverage_bss_vs_clim"] = rc
    return out


res = {}
for s in ["regular", "irregular", "all"]:
    mask = np.ones(len(y), bool) if s == "all" else (strat_of == s)
    if mask.sum() == 0:
        continue
    res[s] = evaluate(mask)

# site-bootstrap of pooled Brier skill gain B3V vs B3 and top-5% lift gain, irregular stratum
rng = np.random.default_rng(0)
for s in ["irregular"]:
    mask = strat_of == s
    sites = np.unique(site[mask]); S = len(sites)
    bysite = {u: np.where(site == u)[0] for u in sites}
    gains, lg = [], []
    for _ in range(200):
        pick = rng.choice(sites, S)
        idx = np.concatenate([bysite[u] for u in pick])
        yy = y[idx]
        bc = brier(clim[idx], yy)
        gains.append(brier(models["B3"][idx], yy) / bc - brier(models["B3V"][idx], yy) / bc)
        lg.append(lift_prec(models["B3V"][idx], yy, .05)[0] - lift_prec(models["B3"][idx], yy, .05)[0])
    res["boot_irregular"] = {
        "pooled_bss_gain_B3V_vs_B3": [float(np.mean(gains)), float(np.percentile(gains, 2.5)), float(np.percentile(gains, 97.5))],
        "lift5_gain_B3V_vs_B3": [float(np.mean(lg)), float(np.percentile(lg, 2.5)), float(np.percentile(lg, 97.5))]}

json.dump(res, open(f"docs/results/{tag}_e13_h{hh}.json", "w"), indent=1)
for s, r in res.items():
    if s.startswith("boot"):
        print(tag, h, s, json.dumps(r)); continue
    print(f"\n== {tag} h={hh} {s} n={r['n']} base={r['base_rate']:.4f}")
    for m in models:
        q = r[m]
        print(f" {m:5s} lift@1% {q['lift@1%']:.2f} @5% {q['lift@5%']:.2f} @10% {q['lift@10%']:.2f} | prec@5% {q['prec@5%']:.3f} | V@.05 {q['value@0.05']:.3f} V@.1 {q['value@0.1']:.3f} V@.3 {q['value@0.3']:.3f}")
    print(" risk-coverage BSS vs clim (coverage: B3/B3V/B3NV):",
          {k: [round(v['B3'], 3), round(v['B3V'], 3), round(v['B3NV'], 3)] for k, v in r["risk_coverage_bss_vs_clim"].items()})
