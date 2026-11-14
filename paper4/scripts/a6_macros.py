"""Writes tex/numbers.tex: every number quoted in the paper text comes from here (built from results/*.csv). Re-run after any result changes."""
import pandas as pd, numpy as np, sys, os, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT
TEX = os.path.join(OUT, "..", "tex", "numbers.tex")
L = []
def sg(x, nd=3, plus=True):
    if x is None or (isinstance(x, float) and np.isnan(x)): return "n/a"
    s = f"{abs(x):.{nd}f}"
    return ("$-$" if round(x, nd) < 0 else ("+" if plus else "")) + s
def ci(m, lo, hi, nd=3): return f"{sg(m, nd)} [{sg(lo, nd)}, {sg(hi, nd)}]"
def put(name, val): L.append("\\expandafter\\def\\csname %s\\endcsname{%s}" % (name, val))
def num(x, nd=0): return f"{x:,.{nd}f}".replace(",", "\\,")
T = {"UP": "UP", "SL": "SL", "Accra": "AC"}
# ceiling
c = pd.read_csv(f"{OUT}/ceiling.csv")
for s, a in T.items():
    for h, hh in [("12h", "12"), ("24h", "24")]:
        for st, tag in [("irregular", ""), ("regular", "reg")]:
            for meas, mt in [("skill_Q1", "Qone"), ("skill_Q0", "Qzero"), ("gain_Q1_Q0", "gain")]:
                r = c[(c.source == s) & (c.horizon == h) & (c.stratum == st) & (c.measure == meas)].iloc[0]
                put(f"ceil{mt}{tag}{a}{hh}", ci(r["median"], r.lo, r.hi)); put(f"ceil{mt}{tag}{a}{hh}m", sg(r["median"])); put(f"ceiln{tag}{a}{hh}", str(int(r.n_sites)))
e = pd.read_csv(f"{OUT}/e15_limit.csv")
for s, a in T.items():
    for st, tag in [("irregular", ""), ("regular", "reg")]:
        r = e[(e.source == s) & (e.stratum == st) & (e.measure == "gap")].iloc[0]; put(f"eps{tag}{a}", ci(r["median"], r.lo, r.hi))
rs = pd.read_csv(f"{OUT}/reserve_q90.csv")
for s, a in T.items():
    for h, hh in [("12h", "12"), ("24h", "24")]:
        for meas, mt in [("sk90_Q1c", "qninety"), ("sk75_Q1c", "qseventyfive")]:
            r = rs[(rs.source == s) & (rs.horizon == h) & (rs.measure == meas)].iloc[0]; put(f"res{mt}{a}{hh}", ci(r["median"], r.lo, r.hi)); put(f"resn{a}{hh}", str(int(r.n_sites)))
# old-site fleet information
f = pd.read_csv(f"{OUT}/fleet_old.csv")
def getf(exp, s, h, meas): return f[(f.experiment == exp) & (f.source == s) & (f.horizon == h) & (f.measure == meas)].iloc[0]
for s, a in T.items():
    for h, hh in [("12h", "12"), ("24h", "24")]:
        r = getf("E29", s, h, "gain_stress"); put(f"edtn{a}{hh}", ci(r["median"], r.lo, r.hi))
        r = getf("E29", s, h, "gain_ctrl"); put(f"edtnctrl{a}{hh}", ci(r["median"], r.lo, r.hi))
        for meas, nm in [("gain_G_Q1", "G"), ("gain_D_Q1", "D"), ("gain_R_Q1", "R"), ("gain_Q3_Q1", "Q")]:
            r = getf("E21/E25", s, h, meas); put(f"eft{nm}{a}{hh}", ci(r["median"], r.lo, r.hi))
    r = getf("E11", s, "6h onset", "nbr_minus_own_bss"); put(f"eeleven{a}", ci(r["median"], r.lo, r.hi, 4))
# cold start, real
cr = pd.read_csv(f"{OUT}/cold_real.csv")
def getc(s, h, b, con): return cr[(cr.source == s) & (cr.horizon == h) & (cr.bucket == b) & (cr.contrast == con)].iloc[0]
for s in ["UP", "SL"]:
    for h, hh in [("12h", "12"), ("24h", "24")]:
        for con, nm in [("COLD-OWN", "prod"), ("COLD-COLDS", "nbr"), ("COLD-FULL", "gapfull"), ("F0-OWN", "fzero"), ("F1-F0", "fone")]:
            r = getc(s, h, "1-14d", con); put(f"cold{nm}{s}{hh}", ci(r["median"], r.lo, r.hi)); put(f"cold{nm}{s}{hh}m", sg(r["median"])); put(f"cold{nm}{s}{hh}lo", sg(r.lo)); put(f"coldn{s}{hh}", str(int(r.n_sites)))
        r = getc(s, h, "14-30d", "COLD-OWN"); put(f"coldlate{s}{hh}", ci(r["median"], r.lo, r.hi))
for b, nm in [("0-1d", "a"), ("1-3d", "b"), ("3-7d", "c"), ("7-14d", "d")]:
    for mdl in ["OWN", "COLD", "F1", "FULL"]:
        r = getc("UP", "24h", b, f"skill_{mdl}"); put(f"curve{mdl}{nm}", ci(r["median"], r.lo, r.hi, 2)); put(f"curve{mdl}{nm}m", sg(r["median"], 2))
# synthetic cold start
fl = pd.read_csv(f"{OUT}/cold_syn_fleets.csv", keep_default_na=False, na_values=[""]) if os.path.exists(f"{OUT}/cold_syn_fleets.csv") else None
if fl is not None:
    for k in sorted(fl.kind.unique()):
        for h, hh in [("12h", "12"), ("24h", "24")]:
            for con, nm in [("COLD-OWN", "prod"), ("COLD-COLDS", "nbr")]:
                g = fl[(fl.kind == k) & (fl.horizon == h) & (fl.contrast == con)]
                if len(g):
                    put(f"syn{nm}{k}{hh}lo", sg(g["median"].min())); put(f"syn{nm}{k}{hh}hi", sg(g["median"].max())); put(f"syn{nm}{k}{hh}mean", sg(g["median"].mean())); put(f"synn{k}", str(len(g)))
                    put(f"syn{nm}{k}{hh}pos", f"{int((g.lo > 0).sum())}/{len(g)}")
# detection
if os.path.exists(f"{OUT}/detect_summary.csv"):
    d = pd.read_csv(f"{OUT}/detect_summary.csv")
    for _, r in d.iterrows():
        nm = f"det{str(r.beta).replace('.', 'p')}{r.horizon[:2]}"
        put(nm + "gain", sg(r.mean_gain, 4)); put(nm + "rate", f"{int(round(r.detect_rate * r.n_fleets))}/{int(r.n_fleets)}"); put(nm + "rateb", f"{int(round(r.rate_001 * r.n_fleets))}/{int(r.n_fleets)}")
# data
dt = pd.read_csv(f"{OUT}/data_table.csv")
for _, r in dt.iterrows():
    a = {"Uttar": "UP", "Sierr": "SL", "Accra": "AC"}[r.fleet[:5]]
    put(f"dpts{a}", num(r.points)); put(f"ddays{a}", num(r.days)); put(f"dobs{a}", f"{r.share_observed:.2f}"); put(f"dnine{a}", num(r.sites_90d)); put(f"dscored{a}", num(r.scored_e14)); put(f"dirr{a}", num(r.e14_irregular)); put(f"dreg{a}", num(r.e14_regular))
    if not np.isnan(r.scored_e30): put(f"dscoredth{a}", num(r.scored_e30))
open(TEX, "w").write("% generated by a6_macros.py from results/*.csv; do not edit\n" + "\n".join(L) + "\n"); print(len(L), "macros")
