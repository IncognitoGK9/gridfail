"""C2 (old sites): gain from fleet / neighbour information over the site's own-history model, irregular sites, from saved per-site CSVs.
E11: nearest-neighbour features on 6 h onset Brier skill (bss_b3n - bss_b3).  E21/E25: Q3-Q1 hidden schedule (not fleet), G-Q1 learned neighbours, D-Q1 nearest-by-distance, R-Q1 random.
E29: shared stress series (gain_stress) and its shifted-series control (gain_ctrl).  Writes results/fleet_old.csv"""
import pandas as pd, numpy as np, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
rows = []
def add(exp, src, hz, meas, vals, seed):
    m, lo, hi, n = boot_median(vals, seed=seed); rows.append(dict(experiment=exp, source=src, horizon=hz, measure=meas, median=m, lo=lo, hi=hi, n_sites=n))
for src, pre in {"UP": "uttar_pradesh", "SL": "sierra_leone", "Accra": "accra_sub"}.items():
    d = rd(f"{pre}_e11_sites.csv"); g = d[d.stratum == "irregular"]
    add("E11", src, "6h onset", "nbr_minus_own_bss", g.bss_b3n - g.bss_b3, 11)
for src, pre in {"UP": "e21_up", "SL": "e21_sl", "Accra": "e21_accra"}.items():
    for h in ["12h", "24h"]:
        d = rd(f"{pre}_e21e25_{h}_sites.csv"); g = d[d.stratum == "irregular"]
        for c in ["gain_Q3_Q1", "gain_G_Q1", "gain_D_Q1", "gain_R_Q1"]:
            add("E21/E25", src, h, c, g[c], 21)
for src, pre in {"UP": "e29_up", "SL": "e29_sl", "Accra": "e29_accra"}.items():
    for h in ["12h", "24h"]:
        d = rd(f"{pre}_e29_dev_{h}_sites.csv"); g = d[d.stratum == "irregular"]
        add("E29", src, h, "gain_stress", g.gain_stress, 29); add("E29", src, h, "gain_ctrl", g.gain_ctrl, 30)
t = pd.DataFrame(rows); t.to_csv(f"{OUT}/fleet_old.csv", index=False)
print(t.round(4).to_string())
