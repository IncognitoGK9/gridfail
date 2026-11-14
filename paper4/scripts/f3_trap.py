"""F3: the evaluation trap. Two contrasts for the cold-start model, at irregular held-out sites, ages 1-14 d:
 COLD - OWN (the headline product gain against the best no-fleet rule) and COLD - COLDS (neighbour information, matched control with shuffled neighbours).
Synthetic: one dot per fleet (planted null; planted shared district rates; planted shared daily shapes). Real: UP and SL with site-bootstrap interval. Built from results/cold_syn_fleets.csv, cold_real.csv."""
import pandas as pd, numpy as np, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import *; from common import OUT
fl = pd.read_csv(f"{OUT}/cold_syn_fleets.csv", keep_default_na=False, na_values=[""]); rl = pd.read_csv(f"{OUT}/cold_real.csv"); rl = rl[rl.bucket == "1-14d"]
cols = [("null", "syn.\nnull"), ("cov1", "syn.\ndistrict"), ("arch1", "syn.\nshapes"), ("UP", "real\nUP"), ("SL", "real\nSL")]
fig, axs = plt.subplots(2, 2, figsize=(6.8, 4.2), sharex=True); rg = np.random.default_rng(2)
for r, con in enumerate(["COLD-OWN", "COLD-COLDS"]):
    for c, h in enumerate(["12h", "24h"]):
        ax = axs[r, c]
        for i, (k, lab) in enumerate(cols):
            if k in ("UP", "SL"):
                g = rl[(rl.source == k) & (rl.horizon == h) & (rl.contrast == con)]
                if len(g): ax.errorbar([i], g["median"], yerr=[g["median"] - g.lo, g.hi - g["median"]], fmt="D", color=C["ink"], ms=4, elinewidth=1, capsize=2)
            else:
                g = fl[(fl.kind == k) & (fl.horizon == h) & (fl.contrast == con)]
                if len(g): ax.errorbar(i + rg.uniform(-0.15, 0.15, len(g)), g["median"], yerr=[g["median"] - g.lo, g.hi - g["median"]], fmt="o", color=C["blue"], ms=3, elinewidth=0.5, alpha=0.8)
        ax.axhline(0, color=C["ink"], lw=0.6)
        if con == "COLD-COLDS": ax.axhline(0.01, color=C["orange"], lw=0.8, ls="--")
        ax.set_title(f"{h}: " + ("product gain, COLD over OWN" if r == 0 else "neighbour gain, COLD over COLDS"), fontsize=8)
for ax in axs[1]: ax.set_xticks(range(len(cols))); ax.set_xticklabels([l for _, l in cols], fontsize=7.5)
axs[0, 0].set_ylabel("skill gain"); axs[1, 0].set_ylabel("skill gain"); fig.tight_layout(); fig.savefig("../figs/f3_trap.pdf"); print("ok f3")
