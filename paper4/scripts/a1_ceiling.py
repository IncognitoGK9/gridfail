"""C1 (ceiling) and C6 (q90 reserve-loss skill): per-site skill over per-site climatology, from the saved E14/E15 per-site CSVs.
Writes results/ceiling.csv, results/e15_limit.csv, results/reserve_q90.csv"""
import pandas as pd, numpy as np, sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from common import *
SRC = {"UP": "uttar_pradesh_up", "SL": "sierra_leone_up", "Accra": "accra_sub_up"}
rows = []
for s, pre in SRC.items():
    for h in ["12h", "24h"]:
        d = rd(f"{pre}_e14_{h}_sites.csv")
        for st in ["irregular", "regular"]:
            g = d[d.stratum == st]
            for col in ["skill_Q0", "skill_Q1", "gain_Q1_Q0"]:
                m, lo, hi, n = boot_median(g[col], seed=1)
                rows.append(dict(source=s, horizon=h, stratum=st, measure=col, median=m, lo=lo, hi=hi, n_sites=n))
pd.DataFrame(rows).to_csv(f"{OUT}/ceiling.csv", index=False)
rows = []
for s, pre in SRC.items():
    d = rd(f"{pre}_e15_sites.csv")
    for st in ["irregular", "regular"]:
        g = d[d.stratum == st]
        for col in ["best_achieved", "pi_max", "gap", "lz_entropy_bits"]:
            m, lo, hi, n = boot_median(g[col], seed=2)
            rows.append(dict(source=s, stratum=st, measure=col, median=m, lo=lo, hi=hi, n_sites=n))
pd.DataFrame(rows).to_csv(f"{OUT}/e15_limit.csv", index=False)
rows = []
for s, pre in {"UP": "ccal_up", "SL": "ccal_sl", "Accra": "ccal_accra"}.items():
    for h in ["12h", "24h"]:
        d = rd(f"{pre}_e14_{h}_sites.csv")
        g = d[d.stratum == "irregular"]
        for col in ["skill_Q1c", "sk75_Q1c", "sk90_Q1c"]:
            m, lo, hi, n = boot_median(g[col], seed=3)
            rows.append(dict(source=s, horizon=h, measure=col, median=m, lo=lo, hi=hi, n_sites=n))
pd.DataFrame(rows).to_csv(f"{OUT}/reserve_q90.csv", index=False)
print(pd.read_csv(f"{OUT}/ceiling.csv").query("stratum=='irregular' and measure=='skill_Q1'").round(4).to_string())
print(pd.read_csv(f"{OUT}/e15_limit.csv").query("measure=='gap'").round(4).to_string())
print(pd.read_csv(f"{OUT}/reserve_q90.csv").round(4).to_string())
