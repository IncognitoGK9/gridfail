"""Appends positive-control macros for the neighbour-graph test (E25 on synthetic data: planted vs null). Run after a6_macros.py."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
def sg(x, d=3): return (f"{x:+.{d}f}").replace("-", "$-$")
def ci(m, lo, hi, d=3): return f"{sg(m,d)} [{sg(lo,d)}, {sg(hi,d)}]"
out = open(f"{os.path.dirname(OUT)}/tex/numbers.tex", "a")
for tag, t in [("planted", "e21syn_planted"), ("null", "e21syn_null")]:
    j = json.load(open(os.path.join(R, f"{t}_e21e25_summary.json")))
    for h in ["12h", "24h"]:
        g = j[h]["irregular"]
        for k, nm in [("gain_G_D", "GD"), ("gain_G_Q1", "G"), ("gain_D_Q1", "D"), ("gain_R_Q1", "R")]:
            out.write("\\expandafter\\def\\csname ctl%s%s%s\\endcsname{%s}\n" % (nm, tag, h[:2], ci(*g[k])))
            out.write("\\expandafter\\def\\csname ctl%s%s%sm\\endcsname{%s}\n" % (nm, tag, h[:2], sg(g[k][0])))
out.close()
