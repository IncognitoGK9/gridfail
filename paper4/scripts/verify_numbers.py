"""Independent check: recompute headline numbers from the per-site CSVs with a different bootstrap seed and compare with tex/numbers.tex."""
import re, os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
t = open(os.path.join(os.path.dirname(OUT), "tex", "numbers.tex")).read()
M = {n: v for n, v in re.findall(r"csname (\w+)\\endcsname\{([^}]*)\}", t)}
num = lambda s: float(s.split()[0].replace("$-$", "-"))
rng = np.random.default_rng(12345); bad = 0
def chk(name, v):
    global bad
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    m = float(np.median(v)); bs = [np.median(rng.choice(v, len(v))) for _ in range(1000)]
    lo, hi = np.percentile(bs, [2.5, 97.5]); got = num(M[name])
    ok = abs(m - got) < 0.0006
    cl = M[name].replace("$-$", "-").replace("[", "").replace("]", "").replace(",", "").split()
    ok2 = len(cl) < 3 or (abs(lo - float(cl[1])) < 0.012 and abs(hi - float(cl[2])) < 0.012)
    bad += (not ok) + (not ok2); print("OK " if ok and ok2 else "BAD", name, f"recomputed {m:+.4f} [{lo:+.4f},{hi:+.4f}] vs paper {M[name]}")
for s, pre in {"UP": "uttar_pradesh_up", "SL": "sierra_leone_up", "Accra": "accra_sub_up"}.items():
    a = {"Accra": "AC"}.get(s, s)
    for h in ["12h", "24h"]:
        d = rd(f"{pre}_e14_{h}_sites.csv"); g = d[d.stratum == "irregular"]
        chk(f"ceilgain{a}{h[:2]}", g.gain_Q1_Q0); chk(f"ceilQzero{a}{h[:2]}", g.skill_Q0); chk(f"ceilQone{a}{h[:2]}", g.skill_Q1)
print("BAD COUNT", bad)
