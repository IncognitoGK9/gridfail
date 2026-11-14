"""C4: detection floor. E29 stress gain (SER - OWN) at irregular sites on synthetic fleets with a planted shared regional stress (beta = gamma),
several seeds per level. Detected = site-bootstrap 95% interval of the median gain above 0 AND shifted-series control interval includes 0.
Also reports the share of fleets that reach the pre-registered size 0.01. Writes results/detect_fleets.csv, results/detect_summary.csv."""
import pandas as pd, numpy as np, sys, os, glob, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
rows = []
for f in sorted(glob.glob(f"{R}/e29syn_b*_s*_e29_dev_*_sites.csv")):
    m = re.match(r".*/e29syn_b([0-9.]+)_s(\d+)_e29_dev_(12h|24h)_sites.csv", f); b, s, h = float(m.group(1)), int(m.group(2)), m.group(3)
    d = pd.read_csv(f); g = d[d.stratum == "irregular"]
    gm, glo, ghi, n = boot_median(g.gain_stress, seed=40 + s); cm, clo, chi, _ = boot_median(g.gain_ctrl, seed=50 + s)
    rows.append(dict(beta=b, seed=s, horizon=h, gain=gm, lo=glo, hi=ghi, ctrl=cm, ctrl_lo=clo, ctrl_hi=chi, n_sites=n,
                     detected=bool(glo > 0 and clo <= 0 <= chi), reaches_001=bool(glo > 0 and gm >= 0.01)))
t = pd.DataFrame(rows); t.to_csv(f"{OUT}/detect_fleets.csv", index=False)
s = t.groupby(["beta", "horizon"]).agg(n_fleets=("seed", "count"), mean_gain=("gain", "mean"), min_gain=("gain", "min"), max_gain=("gain", "max"),
                                         detect_rate=("detected", "mean"), rate_001=("reaches_001", "mean"), mean_ctrl=("ctrl", "mean")).reset_index()
s.to_csv(f"{OUT}/detect_summary.csv", index=False); print(s.round(4).to_string())
