"""F2: cold-start skill by site age, irregular sites, UP and SL, 24 h. Median over sites with site-bootstrap 95% interval. Built from results/cold_real.csv."""
import pandas as pd, numpy as np, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import *; from common import OUT
d = pd.read_csv(f"{OUT}/cold_real.csv"); B = ["0-1d", "1-3d", "3-7d", "7-14d", "14-30d", "30-60d", "60-90d"]
fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.6), sharey=True)
for ax, src in zip(axs, ["UP", "SL"]):
    for m, off in zip(["OWN", "F1", "COLD", "FULL"], [-0.18, -0.06, 0.06, 0.18]):
        g = d[(d.source == src) & (d.horizon == "24h") & (d.contrast == f"skill_{m}")].set_index("bucket").reindex(B)
        x = np.arange(len(B)) + off; col, mk = MODEL[m]
        ax.errorbar(x, g["median"], yerr=[g["median"] - g.lo, g.hi - g["median"]], fmt=mk + "-", color=col, ms=3.2, lw=0.9, elinewidth=0.6, capsize=1.2, label=m)
    ax.axhline(0, color=C["ink"], lw=0.6); ax.set_yscale("symlog", linthresh=0.1); ax.set_xticks(range(len(B))); ax.set_xticklabels(B, rotation=30, ha="right")
    ax.set_title({"UP": "Uttar Pradesh (irregular sites)", "SL": "Sierra Leone (irregular sites)"}[src], fontsize=8); ax.set_xlabel("site age")
axs[0].set_ylabel("median skill vs climatology (symlog)"); axs[0].legend(ncol=3, loc="upper center", bbox_to_anchor=(1.05, -0.28), fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig("../figs/f2_coldstart.pdf"); print("ok f2")
