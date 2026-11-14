"""Builds LaTeX tables from saved results: tex/tab_ceiling.tex, tex/tab_realcold.tex, tex/tab_synth.tex"""
import os, sys, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
T = os.path.join(os.path.dirname(OUT), "tex")
def sg(x, d=3): return (f"{x:+.{d}f}").replace("-", "$-$")
def ci(m, lo, hi, d=3): return f"{sg(m,d)} [{sg(lo,d)}, {sg(hi,d)}]"
NAME = {"UP": "Uttar Pradesh", "SL": "Sierra Leone", "Accra": "Accra"}
c = pd.read_csv(f"{OUT}/ceiling.csv")
L = [r"\begin{tabular}{llrrrrrr}\toprule", r"Source & Sites & \multicolumn{3}{c}{12 h} & \multicolumn{3}{c}{24 h}\\", r" & & $Q_0$ & $Q_1$ & $Q_1{-}Q_0$ & $Q_0$ & $Q_1$ & $Q_1{-}Q_0$\\\midrule"]
for s in ["UP", "SL", "Accra"]:
    for st in ["irregular", "regular"]:
        row = [NAME[s], st[:3] + "."]
        n = None
        for h in ["12h", "24h"]:
            g = c[(c.source == s) & (c.stratum == st) & (c.horizon == h)].set_index("measure")
            row += [sg(g.loc["skill_Q0", "median"]), sg(g.loc["skill_Q1", "median"]), sg(g.loc["gain_Q1_Q0", "median"])]
            n = int(g.loc["gain_Q1_Q0", "n_sites"])
        row[1] += f" ({n})"
        L.append(" & ".join(row) + r"\\")
L += [r"\bottomrule\end{tabular}"]
open(f"{T}/tab_ceiling.tex", "w").write("\n".join(L))
r = pd.read_csv(f"{OUT}/cold_real.csv"); r = r[r.bucket == "1-14d"]
L = [r"\begin{tabular}{lllrr}\toprule", r"Source & Horizon & Contrast & Median [95\% interval] & Sites\\\midrule"]
for s in ["UP", "SL"]:
    for h in ["12h", "24h"]:
        for k in ["COLD-OWN", "COLD-COLDS", "COLD-FULL", "F0-OWN"]:
            g = r[(r.source == s) & (r.horizon == h) & (r.contrast == k)].iloc[0]
            L.append(f"{NAME[s]} & {h[:2]} h & {k.replace('-', '$-$')} & {ci(g['median'], g.lo, g.hi)} & {int(g.n_sites)}\\\\")
L += [r"\bottomrule\end{tabular}"]
open(f"{T}/tab_realcold.tex", "w").write("\n".join(L).replace("COLDS", "COLDS"))
s = pd.read_csv(f"{OUT}/cold_syn_summary.csv", keep_default_na=False, na_values=[""])
KN = {"null": "no planted effect", "cov1": "planted district rates", "arch1": "planted daily shapes"}
L = [r"\begin{tabular}{llrlll}\toprule", r"Synthetic fleets & Horizon & Fleets & COLD$-$OWN & COLD$-$COLDS & COLD$-$FULL\\\midrule"]
for k in ["null", "cov1", "arch1"]:
    for h in ["12h", "24h"]:
        g = s[(s.kind == k) & (s.horizon == h)].set_index("contrast")
        f = lambda c: f"{sg(g.loc[c,'mean_of_fleet_medians'])} [{sg(g.loc[c,'min'])}, {sg(g.loc[c,'max'])}]"
        L.append(f"{KN[k]} & {h[:2]} h & {int(g.loc['COLD-OWN','n_fleets'])} & {f('COLD-OWN')} & {f('COLD-COLDS')} & {f('COLD-FULL')}\\\\")
L += [r"\bottomrule\end{tabular}"]
open(f"{T}/tab_synth.tex", "w").write("\n".join(L))
print("ok tables")
# by-age table
r = pd.read_csv(f"{OUT}/cold_real.csv")
B = ["0-1d", "1-3d", "3-7d", "7-14d", "14-30d", "30-60d", "60-90d"]
L = [r"\begin{tabular}{lrrrr|rrrr}\toprule", r" & \multicolumn{4}{c|}{COLD$-$OWN} & \multicolumn{4}{c}{COLD$-$COLDS}\\", r"Age & UP 12 & UP 24 & SL 12 & SL 24 & UP 12 & UP 24 & SL 12 & SL 24\\\midrule"]
for b in B:
    row = [b.replace("d", " d")]
    for k in ["COLD-OWN", "COLD-COLDS"]:
        for s in ["UP", "SL"]:
            for h in ["12h", "24h"]:
                pass
    cells = []
    for k in ["COLD-OWN", "COLD-COLDS"]:
        for s, h in [("UP", "12h"), ("UP", "24h"), ("SL", "12h"), ("SL", "24h")]:
            g = r[(r.source == s) & (r.horizon == h) & (r.bucket == b) & (r.contrast == k)]
            cells.append(sg(g.iloc[0]["median"], 2 if k == "COLD-OWN" else 3) if len(g) else "--")
    L.append(" & ".join(row + cells) + r"\\")
L += [r"\bottomrule\end{tabular}"]
open(f"{T}/tab_age.tex", "w").write("\n".join(L))
print("ok age")
