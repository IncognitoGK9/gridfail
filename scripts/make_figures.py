"""Figures F2-F5 and table numbers from the per-site CSVs in docs/results (no model runs).

Usage: python scripts/make_figures.py   (run from the repo root; needs pandas, numpy, matplotlib)
Writes paper/figs/f2.pdf ... f5.pdf and prints the numbers used in the tables.
F3 and F4 show per-site distributions at the 6 h scale because per-horizon scores were not stored
(deviation logged); the by-horizon and reliability panels come from E10.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "docs/results/"
OUT = "paper/figs/"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.6, "lines.linewidth": 1.0, "axes.spines.top": False, "axes.spines.right": False})
COL = {"regular": "#1b6ca8", "irregular": "#c8561b"}
SRC = [("uttar_pradesh", "Uttar Pradesh"), ("accra", "Accra"), ("sierra_leone", "Sierra Leone")]
M2 = {"uttar_pradesh": "uttar_pradesh_m2", "accra": "accra_full_m2", "sierra_leone": "sierra_leone_m2"}
E4 = {"uttar_pradesh": "uttar_pradesh_e4", "accra": "accra_full_e4"}


def boot(v, n=4000, seed=0):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    rng = np.random.default_rng(seed)
    m = rng.choice(v, size=(n, len(v))).mean(1)
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


# ---- F2: outage probability by hour -------------------------------------------------------
have_f2 = all(os.path.exists(f"{R}f2_profiles_{k}.csv") for k, _ in SRC)
if not have_f2:
    print("F2 skipped: run scripts/f2_profiles.py first")
fig, ax = plt.subplots(1, 3, figsize=(7.2, 1.55), sharey=False)
for a, (k, name) in zip(ax if have_f2 else [], SRC):
    p = pd.read_csv(f"{R}f2_profiles_{k}.csv")
    for s in ["regular", "irregular"]:
        q = p[p.stratum == s].drop(columns=["site", "stratum"])
        a.plot(range(24), q.mean().to_numpy() * 100, color=COL[s], label=f"{s} (n={len(q)})")
        a.fill_between(range(24), q.quantile(0.25).to_numpy() * 100, q.quantile(0.75).to_numpy() * 100, color=COL[s], alpha=0.15, lw=0)
    a.set_title(name, fontsize=7); a.set_xlabel("local hour"); a.set_xticks([0, 6, 12, 18, 23]); a.legend(frameon=False, fontsize=6)
if have_f2:
    ax[0].set_ylabel("outage probability, %")
    fig.tight_layout(pad=0.4); fig.savefig(OUT + "f2.pdf")
plt.close(fig)

# ---- F3: per-site onset skill, ECDF, with the 0.10 pass mark ------------------------------
fig, ax = plt.subplots(1, 3, figsize=(7.2, 1.55), sharex=True)
for a, (k, name) in zip(ax, SRC):
    d = pd.read_csv(f"{R}{M2[k]}_sites.csv")
    for s in ["regular", "irregular"]:
        v = np.sort(d.loc[d.stratum == s, "bss_m_vs_b0"].dropna().to_numpy())
        a.step(v, np.arange(1, len(v) + 1) / len(v), color=COL[s], label=s, where="post")
    a.axvline(0.10, color="k", ls=":", lw=0.7); a.axvline(0, color="grey", lw=0.5)
    a.set_title(name, fontsize=7); a.set_xlabel("onset BSS vs B0, 6 h"); a.set_xlim(-0.15, 0.45)
ax[0].set_ylabel("share of sites"); ax[0].legend(frameon=False, fontsize=6, loc="lower right")
fig.tight_layout(pad=0.4); fig.savefig(OUT + "f3.pdf"); plt.close(fig)

# ---- F4: per-site duration CRPS gain, ECDF, with the 10 % pass mark -----------------------
fig, ax = plt.subplots(1, 3, figsize=(7.2, 1.55), sharex=True)
for a, (k, name) in zip(ax, SRC):
    d = pd.read_csv(f"{R}{M2[k]}_sites.csv")
    for s in ["regular", "irregular"]:
        v = np.sort(d.loc[d.stratum == s, "crps_gain"].dropna().to_numpy() * 100)
        a.step(v, np.arange(1, len(v) + 1) / len(v), color=COL[s], label=s, where="post")
    a.axvline(10, color="k", ls=":", lw=0.7); a.axvline(0, color="grey", lw=0.5)
    a.set_title(name, fontsize=7); a.set_xlabel("duration CRPS gain vs B1, %"); a.set_xlim(-40, 60)
ax[0].set_ylabel("share of sites"); ax[0].legend(frameon=False, fontsize=6, loc="lower right")
fig.tight_layout(pad=0.4); fig.savefig(OUT + "f4.pdf"); plt.close(fig)

# ---- F5: cold-start curves (E4) -----------------------------------------------------------
order = {"0": 0, "7": 1, "30": 2, "all": 3}
fig, ax = plt.subplots(1, 2, figsize=(3.4, 1.9))
for k, name, c in [("uttar_pradesh", "Uttar Pradesh", "#1b6ca8"), ("accra", "Accra", "#c8561b")]:
    d = pd.read_csv(f"{R}{E4[k]}_sites.csv"); d["N"] = d["N"].astype(str)
    xs = sorted(d.N.unique(), key=lambda s: order[s])
    for j, col, scale in [(0, "bss_m_vs_b0", 1.0), (1, "crps_gain", 100.0)]:
        r = np.array([boot(d.loc[d.N == n, col].to_numpy() * scale) for n in xs])
        # UP N=0 is far below the axis; clip the drawing, note in the caption
        ax[j].errorbar(range(len(xs)), r[:, 0], yerr=[r[:, 0] - r[:, 1], r[:, 2] - r[:, 0]], color=c, marker="o", ms=2.5, capsize=1.5, lw=0.8, label=name)
        ax[j].set_xticks(range(len(xs))); ax[j].set_xticklabels(["0", "7", "30", "all"]); ax[j].set_xlabel("days of site records $N$")
ax[0].set_ylabel("onset BSS vs B0"); ax[0].set_ylim(-0.15, 0.12); ax[1].set_ylabel("duration CRPS gain, %")
ax[0].axhline(0, color="grey", lw=0.5); ax[1].axhline(0, color="grey", lw=0.5); ax[0].legend(frameon=False, fontsize=6)
fig.tight_layout(pad=0.4); fig.savefig(OUT + "f5.pdf"); plt.close(fig)

# ---- E10 (from experiments/e6_e10.py): onset BSS by horizon and reliability --------------------------
E10 = {"uttar_pradesh": "uttar_pradesh", "accra": "accra_sub", "sierra_leone": "sierra_leone"}
if all(os.path.exists(f"{R}{t}_e10_horizon.csv") for t in E10.values()):
    fig, ax = plt.subplots(2, 3, figsize=(7.2, 3.2))
    for j, (k, name) in enumerate(SRC):
        hz = pd.read_csv(f"{R}{E10[k]}_e10_horizon.csv"); rl = pd.read_csv(f"{R}{E10[k]}_e10_reliability.csv")
        for s_ in ["regular", "irregular"]:
            g = hz[hz.stratum == s_].groupby("h_bins").bss_m2.median()
            ax[0, j].plot(g.index / 2, g.values, color=COL[s_], marker="o", ms=2.5, label=s_)
            r = rl[(rl.kind == "onset6h") & (rl.stratum == s_)]
            for mdl, ls in (("M2", "-"), ("B0", "--")):
                q = r[r.model == mdl]
                ax[1, j].plot(q.p_mean, q.y_mean, color=COL[s_], ls=ls, marker="o" if mdl == "M2" else None, ms=2.5, lw=0.8)
        ax[0, j].axhline(0.10, color="k", ls=":", lw=0.7); ax[0, j].axhline(0, color="grey", lw=0.5)
        ax[0, j].set_title(name, fontsize=7); ax[0, j].set_xlabel("horizon, h")
        lim = max(0.05, float(rl[rl.kind == "onset6h"][["p_mean", "y_mean"]].max().max()))
        ax[1, j].plot([0, lim], [0, lim], color="grey", lw=0.5); ax[1, j].set_xlabel("predicted P(failure within 6 h)")
    ax[0, 0].set_ylabel("median onset BSS vs B0"); ax[1, 0].set_ylabel("observed frequency")
    ax[0, 0].legend(frameon=False, fontsize=6)
    fig.tight_layout(pad=0.4); fig.savefig(OUT + "f_e10.pdf"); plt.close(fig)
    print("== E10 expected calibration error (6 h onset, all sites)")
    for k, name in SRC:
        sm = __import__("json").load(open(f"{R}{E10[k]}_e6_summary.json"))["ece"]
        print(name, {m: round(sm[f"onset6h_{m}_all"], 4) for m in ("M2", "B0")}, "duration 2 h M2:", round(sm["dur2h_M2_all"], 4))
    print("== E6 baselines: median onset BSS vs B0 (share of sites >= 0.10), by stratum")
    for k, name in SRC:
        sm = __import__("json").load(open(f"{R}{E10[k]}_e6_summary.json"))["by_stratum"]
        for st in ("regular", "irregular"):
            d = sm.get(st, {})
            print(f"{name:14s} {st:9s}", {c[4:]: f"{v['median']:.3f} ({100 * v['share_ge_0_10']:.0f}%)" for c, v in d.items() if c in ("bss_m2", "bss_b2", "bss_b3", "bss_b4")},
                  "| M2-B3:", f"{d.get('bss_m2_minus_bss_b3', {}).get('mean', float('nan')):+.3f}", d.get("bss_m2_minus_bss_b3", {}).get("ci"))

# ---- numbers for the tables ---------------------------------------------------------------
print("== Table II intervals (CRPS gain %, mean and 95% bootstrap over sites)")
for k, name in SRC:
    d = pd.read_csv(f"{R}{M2[k]}_sites.csv")
    for s in ["regular", "irregular"]:
        m, lo, hi = boot(d.loc[d.stratum == s, "crps_gain"].to_numpy() * 100)
        print(f"{name:14s} {s:9s} n={int((d.stratum == s).sum()):4d} median BSS {d.loc[d.stratum == s, 'bss_m_vs_b0'].median():.3f} "
              f">=0.10 {100 * (d.loc[d.stratum == s, 'bss_m_vs_b0'] >= 0.1).mean():.0f}%  CRPS {m:.1f} ({lo:.1f}, {hi:.1f})")
print("== H4 retention check (means)")
for k, name in SRC[:2]:
    d = pd.read_csv(f"{R}{E4[k]}_sites.csv"); d["N"] = d["N"].astype(str)
    g = d.groupby("N")["bss_m_vs_b0"].mean()
    print(name, {n: round(float(g[n]), 3) for n in g.index}, "retention@30 =", round(float(g["30"] / g["all"]), 2))
