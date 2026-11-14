"""20-second check of the torch + lightgbm OpenMP clash. Usage: python scripts/omp_check.py <threads>"""
import os, sys, time
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import lightgbm as lgb
import torch, numpy as np
m = torch.nn.Sequential(torch.nn.Linear(40, 128), torch.nn.ReLU(), torch.nn.Linear(128, 1)); o = torch.optim.Adam(m.parameters())
X = torch.randn(50000, 40)
for _ in range(3):
    l = m(X).pow(2).mean(); o.zero_grad(); l.backward(); o.step()
Xn = np.random.rand(50000, 30).astype(np.float32); y = (Xn[:, 0] > .9) * 1
t = time.time(); th = int(sys.argv[1])
lgb.train(dict(objective="binary", verbose=-1, num_threads=th), lgb.Dataset(Xn, y), 50)
print(f"threads={th}: OK in {time.time()-t:.1f}s")
