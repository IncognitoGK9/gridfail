"""F4: ceiling. Per-site pinball skill of the old-site model over per-site climatology at irregular sites, by fleet and horizon. Built from the per-site E14 CSVs (docs/results)."""
import pandas as pd, numpy as np, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import *; from common import *
SRC = {"UP": "uttar_pradesh_up", "SL": "sierra_leone_up", "Accra": "accra_sub_up"}
fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.6), sharey=True); rg = np.random.default_rng(3)
for ax, h in zip(axs, ["12h", "24h"]):
    for i, (s, pre) in enumerate(SRC.items()):
        d = rd(f"{pre}_e14_{h}_sites.csv"); v = d[d.stratum == "irregular"].skill_Q1.to_numpy()
        ax.scatter(i + rg.uniform(-0.22, 0.22, len(v)), v, s=5, color=[C["blue"], C["orange"], C["aqua"]][i], alpha=0.45, lw=0, label=None)
        m, lo, hi, n = boot_median(v, seed=1); ax.errorbar([i], [m], yerr=[[m - lo], [hi - m]], fmt="D", color=C["ink"], ms=4, elinewidth=1, capsize=2)
        ax.text(i, 0.31, f"{m:+.3f}\n(n={n})", ha="center", va="top", fontsize=6.5, color=C["sec"])
    ax.axhline(0, color=C["ink"], lw=0.6); ax.set_ylim(-0.25, 0.32); ax.set_xticks(range(3)); ax.set_xticklabels(list(SRC)); ax.set_title(f"{h} window", fontsize=8)
axs[0].set_ylabel("skill over per-site climatology"); fig.tight_layout(); fig.savefig("../figs/f4_ceiling.pdf"); print("ok f4")
