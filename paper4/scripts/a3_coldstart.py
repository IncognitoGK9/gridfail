"""C3 (trap), C5 (cold-start value), C2 (new-site neighbours). From per-site E30 CSVs, real (UP, SL) and synthetic fleets (sy_*).
Contrasts (per held-out irregular site, median over sites, site bootstrap):
  COLD-OWN  product gain over the best no-fleet new-site rule         F0-OWN  gain of GENERIC fleet borrowing (calendar only, knows nothing of the site)
  COLD-F0   gain of the site's own early data on top of generic borrowing (the strong baseline)       COLD-COLDS  neighbour gain (shuffled-neighbour control)
Writes results/cold_real.csv (by bucket), results/cold_syn_fleets.csv (one row per fleet and contrast), results/cold_syn_summary.csv (across seeds)."""
import pandas as pd, numpy as np, sys, os, glob, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
CON = {"COLD-OWN": ("sk_COLD", "sk_OWN"), "F0-OWN": ("sk_F0", "sk_OWN"), "COLD-F0": ("sk_COLD", "sk_F0"), "COLD-COLDS": ("sk_COLD", "sk_COLDS"), "COLD-FULL": ("sk_COLD", "sk_FULL"), "F1-F0": ("sk_F1", "sk_F0")}
BUCK = ["0-1d", "1-3d", "3-7d", "7-14d", "14-30d", "30-60d", "60-90d", "1-14d", "all90"]
def one(d, st="irregular", bks=BUCK, tag=None, seed=5):
    rows = []
    for bk in bks:
        g = d[(d.stratum == st) & (d.bucket == bk)]
        if len(g) < 3: continue
        for nm, (a, b) in CON.items():
            m, lo, hi, n = boot_median(g[a] - g[b], seed=seed); rows.append(dict(bucket=bk, contrast=nm, median=m, lo=lo, hi=hi, n_sites=n))
        for mdl in ["OWN", "F0", "F1", "COLD", "COLDS", "FULL"]:
            m, lo, hi, n = boot_median(g[f"sk_{mdl}"], seed=seed); rows.append(dict(bucket=bk, contrast="skill_" + mdl, median=m, lo=lo, hi=hi, n_sites=n))
    return pd.DataFrame(rows)
real = []
for src, pre in {"UP": "e30_up", "SL": "e30_sl"}.items():
    for h in ["12h", "24h"]:
        t = one(rd(f"{pre}_e30_{h}_sites.csv")); t.insert(0, "horizon", h); t.insert(0, "source", src); real.append(t)
pd.concat(real).to_csv(f"{OUT}/cold_real.csv", index=False)
fl = []
for f in sorted(glob.glob(f"{R}/sy_*_e30_*_sites.csv")):
    m = re.match(r".*/sy_(.+?)_e30_(12h|24h)_sites.csv", f); name, h = m.group(1), m.group(2)
    kind, seed = name.rsplit("_s", 1)
    t = one(pd.read_csv(f), bks=["1-14d"], seed=6); t["fleet"] = name; t["kind"] = kind; t["seed"] = int(seed); t["horizon"] = h; fl.append(t)
if fl:
    fl = pd.concat(fl); fl.to_csv(f"{OUT}/cold_syn_fleets.csv", index=False)
    s = []
    for (k, h, c), g in fl[~fl.contrast.str.startswith("skill_")].groupby(["kind", "horizon", "contrast"]):
        v = g["median"].to_numpy(); mm, lo, hi, n = boot_median(v, seed=7)
        s.append(dict(kind=k, horizon=h, contrast=c, mean_of_fleet_medians=float(v.mean()), min=float(v.min()), max=float(v.max()), n_fleets=len(v), share_fleets_ci_above0=float((g.lo > 0).mean())))
    pd.DataFrame(s).to_csv(f"{OUT}/cold_syn_summary.csv", index=False)
    print(pd.DataFrame(s).round(4).to_string())
r = pd.concat(real)
print(r[(r.bucket == "1-14d") & r.contrast.isin(["COLD-OWN", "F0-OWN", "COLD-F0", "COLD-COLDS", "COLD-FULL"])].round(4).to_string())
print(r[(r.source == "UP") & (r.horizon == "24h") & r.contrast.str.startswith("skill_") & r.contrast.isin(["skill_OWN", "skill_COLD", "skill_FULL", "skill_F1"])].round(3).to_string())
