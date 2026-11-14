#!/usr/bin/env python3
"""Synthetic fleet v2: fast (vectorised over sites), same file format as the real data, PLANTED effects with known truth.
Usage: python experiments/synth2_make.py <out_prefix> [--arch A] [--cov C] [--alpha a] [--beta b] [--gamma g] [--n 120] [--days 540] [--seed 0]
Irregular sites (odd index) get random on/off; regular sites (even index) get a fixed daily cut window plus rare random faults.
Planted effects (all default 0 = null):
  --arch  0..1  Daily-shape sharing. 0: every irregular site has its own random-phase daily shape (nothing to borrow).
                1: every site follows one of 3 shared archetypes (morning, evening, night peak). A new site can learn WHICH archetype from a few days.
  --cov   0..1  Place sharing. District (8 districts, known from lat/lon) sets the site's base outage rate and repair speed.
                0: nothing to borrow from neighbours. 1: rate fully set by district. Marginal spread of rates is the same for every value.
  --alpha       own self-excitation (a site that just went down goes down again).
  --beta, --gamma  weak shared regional stress on onset / restoration (default 0).
  --volt  0..1  Voltage warning. Chance that an irregular-site outage is preceded by a voltage sag (ramp down 12-30 V over the 1-5 h before the cut). 0 = no warnings.
  --vprec 0..1  Share of sags that are real (followed by a cut). The rest are false alarms of the same shape (default 0.5).
  --degrade d   Slow wear-out. 'degfrac' of irregular sites degrade: from a random start in the first half of the record their cut rate rises smoothly (cut rate x exp(1.5*d*g), g ramps 0 to 1 over 240 days)
                and repairs slow down, while their mean voltage drifts down (up to 25 V) and gets noisier. 0 = no wear-out.
  --degfrac f   share of irregular sites that degrade (default 0.25).
Extra files when --volt or --degrade is set: <out>_volt.pkl (30-min mean voltage, NaN when down, same layout as the real *_volt.pkl) and <out>_truth.csv (site, degrading, start_day, n_cuts, n_sags_real, n_sags_false).
"""
import argparse, numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--arch", type=float, default=0.0); ap.add_argument("--cov", type=float, default=0.0)
ap.add_argument("--alpha", type=float, default=0.3); ap.add_argument("--beta", type=float, default=0.0); ap.add_argument("--gamma", type=float, default=0.0)
ap.add_argument("--volt", type=float, default=0.0); ap.add_argument("--vprec", type=float, default=0.5); ap.add_argument("--degrade", type=float, default=0.0); ap.add_argument("--degfrac", type=float, default=0.25)
ap.add_argument("--n", type=int, default=120); ap.add_argument("--days", type=int, default=540); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
rng = np.random.default_rng(a.seed); T = 48 * a.days; n = a.n
idx = pd.date_range("2023-08-01", periods=T, freq="30min", tz="UTC")
slot = np.arange(T) % 48
# hidden regional stress (weak by default)
e = rng.normal(size=T); S = np.zeros(T)
for t in range(1, T): S[t] = 0.985 * S[t - 1] + 0.17 * e[t]
S = S / S.std()
# districts and coordinates
D = 8; dist = rng.integers(0, D, n)
cx = np.array([(d % 4) * 0.5 for d in range(D)]); cy = np.array([(d // 4) * 0.5 for d in range(D)])
lat = 7.0 + cy[dist] + rng.normal(0, 0.04, n); lon = -14.0 + cx[dist] + rng.normal(0, 0.04, n)
zd, zrd = rng.normal(size=D), rng.normal(size=D); zs, zrs = rng.normal(size=n), rng.normal(size=n)
mix = np.sqrt(max(1 - a.cov ** 2, 0))
h0 = np.exp(np.log(0.012) + 0.5 * (a.cov * zd[dist] + mix * zs)); r0 = np.exp(np.log(0.22) + 0.4 * (a.cov * zrd[dist] + mix * zrs))
# daily shape table (48, n)
sl = np.arange(48)[:, None]
own_peak = rng.uniform(0, 2 * np.pi, n)[None, :]; own_amp = rng.uniform(0.2, 0.8, n)[None, :]
own_prof = 1 + own_amp * np.cos(2 * np.pi * sl / 48 - own_peak)
arch_peaks = np.array([14, 38, 4]) / 48 * 2 * np.pi; k_arch = rng.integers(0, 3, n)
arch_prof = 1 + 0.8 * np.cos(2 * np.pi * sl / 48 - arch_peaks[k_arch][None, :])
prof = (1 - a.arch) * own_prof + a.arch * arch_prof
reg = (np.arange(n) % 2 == 0)
degr = (~reg) & (rng.random(n) < a.degfrac) & (a.degrade > 0); start = rng.integers(0, T // 2, n)
G = np.zeros((T, n), np.float32)
for j in np.where(degr)[0]: G[:, j] = np.clip((np.arange(T) - start[j]) / (240 * 48), 0, 1)
# regular-site cut windows (fixed daily window with 12% skipped days)
win = np.zeros((T, n), bool)
for j in np.where(reg)[0]:
    st = rng.integers(0, 48); ln = rng.integers(4, 12); w = ((slot - st) % 48) < ln
    skip = rng.random(T // 48 + 1) < 0.12; win[:, j] = w & ~np.repeat(skip, 48)[:T]
U1, U2 = rng.random((T, n), dtype=np.float32), rng.random((T, n), dtype=np.float32)
up = np.ones(n, bool); recent = np.zeros(n); M = np.ones((T, n), np.float32)
for t in range(T):
    s = slot[t]
    h = np.minimum(h0 * prof[s] * np.exp(a.beta * S[t] + 1.5 * a.degrade * G[t]) * (1 + a.alpha * recent), 0.9)
    r = np.minimum(r0 * np.exp(-a.gamma * S[t] - 0.8 * a.degrade * G[t]), 0.9)
    go_down = up & (U1[t] < np.where(reg, 0.002, h)); go_up = (~up) & (U2[t] < np.where(reg, 0.4, r))
    recent = np.where(go_down & ~reg, np.minimum(recent + 1, 3), recent) * np.where(reg, 1.0, 0.97)
    up = (up & ~go_down) | go_up
    M[t] = np.where(reg, ~(win[t] | ~up), up).astype(np.float32)
cols = [f"S{j:03d}" for j in range(n)]
pd.DataFrame(M, index=idx, columns=cols).to_pickle(a.out + "_bins.pkl")
pd.DataFrame({"": cols, "lat": lat, "lon": lon, "district": [f"D{d}" for d in dist]}).set_index("").to_csv(a.out + "_devices.csv")
if a.volt > 0 or a.degrade > 0:
    V = 230.0 + 3.0 * np.cos(2 * np.pi * (slot[:, None] - 38) / 48) + rng.normal(0, 1.0, (T, n))
    ar = np.zeros((T, n), np.float32); w = rng.normal(0, 0.6, (T, n)).astype(np.float32)
    for t in range(1, T): ar[t] = 0.9 * ar[t - 1] + w[t]
    V = V + ar + (-25.0 * G) + rng.normal(0, 1.0, (T, n)) * (1 + 2.0 * G)
    n_real = np.zeros(n, int); n_false = np.zeros(n, int); n_cut = np.zeros(n, int)
    def sag(j, t_end, L, dep):
        lo = max(t_end - L, 0); V[lo:t_end, j] -= dep * np.linspace(0.15, 1.0, t_end - lo)
    for j in np.where(~reg)[0]:
        on = np.where((M[1:, j] == 0) & (M[:-1, j] == 1))[0] + 1; n_cut[j] = len(on)
        if a.volt > 0:
            hit = on[rng.random(len(on)) < a.volt]; n_real[j] = len(hit)
            for t_on in hit: sag(j, int(t_on), int(rng.integers(2, 11)), float(rng.uniform(12, 30)))
            nf = int(round(len(hit) * (1 - a.vprec) / max(a.vprec, 1e-6))); n_false[j] = nf
            for t_f in rng.integers(20, T - 20, nf):
                if M[max(t_f - 12, 0):t_f + 12, j].min() == 1: sag(j, int(t_f), int(rng.integers(2, 11)), float(rng.uniform(12, 30)))
    V = np.where(M > 0, V, np.nan).astype(np.float32)
    pd.DataFrame(V, index=idx, columns=cols).to_pickle(a.out + "_volt.pkl")
    pd.DataFrame(dict(site=cols, degrading=degr, start_day=np.where(degr, start / 48, np.nan), n_cuts=n_cut, n_sags_real=n_real, n_sags_false=n_false)).to_csv(a.out + "_truth.csv", index=False)
print("made", a.out, f"arch={a.arch} cov={a.cov} alpha={a.alpha} beta={a.beta} gamma={a.gamma} volt={a.volt} vprec={a.vprec} degrade={a.degrade}", "mean down share", round(1 - float(M.mean()), 4))
