#!/usr/bin/env python3
"""Make fake sites with PLANTED effects, in the same file format as the real data.
Usage: python experiments/synth_make.py <out_prefix> <beta> <gamma> <alpha> [seed]
beta  = how strongly hidden regional stress raises the chance of going down
gamma = how strongly stress slows restoration (restoration wave)
alpha = own self-excitation (a site that was just down goes down again)
Half the sites are 'regular' (a fixed daily cut window, same hours) and half 'irregular' (random on/off).
All fleet effects act ONLY on irregular sites' random part, so we know the truth."""
import sys, numpy as np, pandas as pd
out, beta, gamma, alpha = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]); seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
rng = np.random.default_rng(seed); T = 48 * 540; n = 120
idx = pd.date_range("2023-08-01", periods=T, freq="30min", tz="UTC")
S = np.zeros(T); e = rng.normal(size=T)
for t in range(1, T): S[t] = 0.985 * S[t - 1] + 0.17 * e[t]   # hidden stress, memory about 3 days
S = S / S.std()
slot = (np.arange(T) % 48)
M = np.ones((T, n), np.float32)
for j in range(n):
    h0 = np.exp(rng.normal(np.log(0.012), 0.5)); r0 = np.exp(rng.normal(np.log(0.22), 0.4))
    peak = rng.uniform(0, 2 * np.pi); amp = rng.uniform(0.2, 0.8)
    reg = j % 2 == 0
    if reg:
        st = rng.integers(0, 48); ln = rng.integers(4, 12); win = ((slot - st) % 48) < ln
        skip = rng.random(T // 48) < 0.12   # some days no cut
        win = win & ~np.repeat(skip, 48)[:T]
    up = 1; down_since = 0; recent = 0.0
    for t in range(T):
        tod = 1 + amp * np.cos(2 * np.pi * slot[t] / 48 - peak)
        if reg:
            # small random extra faults only, no fleet effect
            if up and rng.random() < 0.002: up = 0
            elif (not up) and rng.random() < 0.4: up = 1
            M[t, j] = 0 if (win[t] or not up) else 1
        else:
            if up:
                h = h0 * tod * np.exp(beta * S[t]) * (1 + alpha * recent)
                if rng.random() < min(h, 0.9): up = 0; recent = min(recent + 1, 3)
            else:
                r = r0 * np.exp(-gamma * S[t])
                if rng.random() < min(r, 0.9): up = 1
            recent *= 0.97
            M[t, j] = 1.0 if up else 0.0
cols = [f"S{j:03d}" for j in range(n)]
pd.DataFrame(M, index=idx, columns=cols).to_pickle(out + "_bins.pkl")
pd.DataFrame(dict(zip(["Unnamed: 0", "lat", "lon", "district"], [cols, rng.uniform(7, 9, n), rng.uniform(-14, -12, n), [np.nan] * n]))).to_csv(out + "_devices.csv", index=False)
print("made", out, "mean down share", 1 - M.mean())
