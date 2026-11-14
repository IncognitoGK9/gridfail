import sys, numpy as np, pandas as pd
rg = np.random.default_rng(0)
def boot(v):
    v = np.asarray(v); b = [np.median(rg.choice(v, len(v))) for _ in range(2000)]
    return np.median(v), np.percentile(b, 2.5), np.percentile(b, 97.5)
fmt = lambda t: f"{t[0]:+.4f} [{t[1]:+.4f},{t[2]:+.4f}]"
for src in sys.argv[1:]:
    for h in ["12h", "24h"]:
        df = pd.read_csv(f"docs/results/{src}_e30_{h}_sites.csv")
        for st in ["irregular", "regular"]:
            for bk in ["1-14d", "14-30d", "60-90d", "all90"]:
                g = df[(df.stratum == st) & (df.bucket == bk)]
                if len(g) < 3: continue
                print(f"{src} {h} {st:9s} {bk:6s} n={len(g):3d} | COLD-OWNAGE {fmt(boot(g.sk_COLD-g.sk_OWN))} | COLD-FULL {fmt(boot(g.sk_COLD-g.sk_FULL))} | neighbours COLD-COLDS {fmt(boot(g.sk_COLD-g.sk_COLDS))} | F1-F0 {fmt(boot(g.sk_F1-g.sk_F0))} | skill COLD {g.sk_COLD.median():+.3f} FULL {g.sk_FULL.median():+.3f}")
