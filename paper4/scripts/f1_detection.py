"""F1: detection floor. Recovered stress gain against planted stress size (beta = gamma), per synthetic fleet (dots) and mean (line); shifted-series control in grey. Built from results/detect_fleets.csv."""
import pandas as pd, numpy as np, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import *; from common import OUT
t = pd.read_csv(f"{OUT}/detect_fleets.csv"); lv = sorted(t.beta.unique()); pos = {b: i for i, b in enumerate(lv)}
fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.5), sharey=True); rg = np.random.default_rng(1)
for ax, h in zip(axs, ["12h", "24h"]):
    g = t[t.horizon == h]; x = g.beta.map(pos).to_numpy() + rg.uniform(-0.12, 0.12, len(g))
    ax.errorbar(x, g.gain, yerr=[g.gain - g.lo, g.hi - g.gain], fmt="o", color=C["blue"], ms=3, elinewidth=0.5, capsize=0, alpha=0.8, label="recovered gain (per fleet, 95% interval)")
    mu = g.groupby("beta").gain.mean(); ax.plot([pos[b] for b in mu.index], mu.values, "-", color=C["blue"], lw=1.0)
    ax.scatter(g.beta.map(pos) + 0.2, g.ctrl, s=8, marker="x", color=C["sec"], lw=0.7, label="shifted-series control")
    ax.axhline(0.01, color=C["orange"], lw=0.8, ls="--", label="pre-set size 0.01"); ax.axhline(0, color=C["ink"], lw=0.6)
    ax.set_xticks(range(len(lv))); ax.set_xticklabels([f"{b:g}" for b in lv]); ax.set_xlabel(r"planted stress size $\beta=\gamma$"); ax.set_title(f"{h} window", fontsize=8)
axs[0].set_ylabel("stress gain over own-history model"); axs[0].legend(loc="upper left", fontsize=6)
fig.tight_layout(); fig.savefig("../figs/f1_detection.pdf"); print("ok f1")
