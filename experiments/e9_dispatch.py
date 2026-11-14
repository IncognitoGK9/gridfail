#!/usr/bin/env python3
"""E9 dispatch regret: what the survival model's hazards are worth to a pre-charge controller (decisions D44-D46).
Usage: python experiments/e9_dispatch.py <bins.pkl> <devices.csv> <tag>
Needs data/derived/<tag>_m2_test_hazards.npz from experiments/e6_e10.py run with GRIDFAIL_TEST_STRIDE=4.
Environment (synthetic, labelled so): one 30-min step, a health-facility load, PV from ERA5 irradiance at the site,
a battery with throughput wear and a reserve floor, an optional diesel set, a flat grid tariff, an unserved-energy
penalty. The grid state is the site's real availability in its last six months, in complete days, with the battery
reset to half full at the start of each day. Regret = day cost of a controller minus the cost of the perfect-foresight
linear programme (HiGHS), which knows the day's grid state. Stored energy at the end of the day is valued at the grid
import it displaces later (tariff x efficiency) in the controllers and in the LP alike. Above its reserve the battery
shifts PV to the evening, so a larger reserve costs shifting value; that is the trade-off the hazards inform.
Controllers differ only in the reserve they hold, set every 2 h by a newsvendor rule on the expected outage energy:
  none  reserve floor only        full  always full        clim  smoothed time-of-day onset hazards (B0s)
  ctmc  constant onset rate and geometric duration (the Enyam assumption)      surv  the survival model's onset hazards
Outage duration for clim and surv is the site's own elapsed-time distribution at age 0 (B1); ctmc uses a geometric
distribution with the same mean. Writes docs/results/<tag>_e9_sites.csv and <tag>_e9_summary.json."""
import json, os, sys
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, pandas as pd
from scipy.optimize import linprog

from e1_e3 import clock_tables, TZ, K
from e3b import log
from e5_weather import load_sites, attach_weather
from gridfail import metrics
from gridfail.baselines import Climatology, ElapsedTimeHazard
from gridfail.events import outage_events
from gridfail.regularity import stratify

DT = 0.5
COMMON = dict(pv_kwp=10.0, cap=20.0, pmax=5.0, eff=0.95, smin=0.2, tariff=0.15, wear=0.05, pen=2.0, gmax=20.0)
ARCH = {"battery": dict(COMMON, diesel_kw=0.0, diesel_cost=0.0),
        "hybrid": dict(COMMON, diesel_kw=6.0, diesel_cost=0.5)}
POLICIES = ["none", "full", "clim", "ctmc", "surv"]
REPLAN, KPLAN, DMAX = 4, 24, 96


def load_profile(index):
    h = index.tz_convert(TZ).hour.to_numpy() + index.tz_convert(TZ).minute.to_numpy() / 60
    return np.where((h >= 7) & (h < 18), 4.5, np.where((h >= 18) & (h < 22), 3.0, 2.0))


def pv_profile(site, index, kwp):
    ghi = site["wx"]["shortwave_radiation"].reindex(index.floor("h")).to_numpy()
    return kwp * np.clip(np.nan_to_num(ghi), 0, None) / 1000.0 * 0.85


def dur_pmf_b1(b1):
    r = b1.r[1:DMAX + 1]
    surv = np.concatenate([[1.0], np.cumprod(1 - r)[:-1]])
    pmf = r * surv
    pmf[-1] += max(0.0, 1.0 - pmf.sum())
    return pmf / pmf.sum()


def dur_pmf_geom(mean_bins):
    p = 1.0 / max(mean_bins, 1.0)
    pmf = p * (1 - p) ** np.arange(DMAX)
    pmf[-1] += max(0.0, 1.0 - pmf.sum())
    return pmf / pmf.sum()


def reserve(h, pmf, cs, t, ar):
    """Newsvendor reserve (kWh in the battery) from onset hazards h over the next KPLAN bins."""
    cu = (min(ar["pen"], ar["diesel_cost"]) if ar["diesel_kw"] > 0 else ar["pen"]) - ar["tariff"]
    co = ar["tariff"] + ar["wear"]
    q = cu / (cu + co)
    h = np.clip(np.asarray(h, float)[:KPLAN], 0, 1)
    pk = h * np.concatenate([[1.0], np.cumprod(1 - h)[:-1]])
    p_none = float(np.prod(1 - h))
    if p_none >= q:
        return ar["smin"] * ar["cap"]
    n = len(cs) - 1
    ks = np.arange(1, KPLAN + 1)[:, None]; ds = np.arange(1, DMAX + 1)[None, :]
    a = np.minimum(t + ks, n); b = np.minimum(t + ks + ds, n)
    need = (cs[b] - cs[a]) / ar["eff"]
    prob = pk[:, None] * pmf[None, :]
    v, w = need.ravel(), prob.ravel()
    o = np.argsort(v); v, w = v[o], w[o]
    cum = p_none + np.cumsum(w)
    i = int(np.searchsorted(cum, q))
    return float(min(ar["cap"], ar["smin"] * ar["cap"] + v[min(i, len(v) - 1)]))


def simulate(up, load, pv, target_at, ar, s0):
    """Day cost of a controller. target_at(j, s) returns the reserve to hold from bin j (called at replan bins)."""
    s, cost, tgt = s0, 0.0, ar["smin"] * ar["cap"]
    smin, cap, eff, pmax = ar["smin"] * ar["cap"], ar["cap"], ar["eff"], ar["pmax"]
    for j in range(len(up)):
        if j % REPLAN == 0 and up[j]:
            tgt = target_at(j, s)
        net = load[j] - pv[j]
        ch = dis = g = dsl = u = 0.0
        room = (cap - s) / (eff * DT)
        if up[j]:
            if net <= 0:
                ch = min(-net, pmax, room)
            else:
                dis = min(net, pmax, max(0.0, (s - max(smin, tgt)) * eff / DT))     # shift stored energy above the reserve
                g = net - dis
            want = max(0.0, (tgt - s) / (eff * DT) - ch)
            extra = min(want, pmax - ch, room - ch)
            ch += extra; g += extra
            cost += ar["tariff"] * g * DT + ar["wear"] * 0.5 * (ch + dis) * DT
        else:
            if net <= 0:
                ch = min(-net, pmax, room)
            else:
                dis = min(net, pmax, max(0.0, (s - smin) * eff / DT))
                rem = net - dis
                dsl = min(rem, ar["diesel_kw"]); u = rem - dsl
            cost += ar["diesel_cost"] * dsl * DT + ar["pen"] * u * DT + ar["wear"] * 0.5 * (ch + dis) * DT
        s += eff * ch * DT - dis * DT / eff
    return cost - tv(ar) * (s - s0)


def tv(ar):
    """Terminal value of one stored kWh: the grid import it displaces later, less the round-trip loss."""
    return ar["tariff"] * ar["eff"]


def oracle_cost(up, load, pv, ar, s0):
    """Perfect-foresight LP for one day (battery kept for outages: no discharge while the grid is up)."""
    T = len(up)
    nv = 6 * T + T                       # g, ch, dis, dsl, u, curt per bin, then SOC
    ix = lambda k, t: k * T + t          # 0 g, 1 ch, 2 dis, 3 dsl, 4 u, 5 curt
    c = np.zeros(nv)
    c[ix(0, 0):ix(0, 0) + T] = ar["tariff"] * DT
    c[ix(1, 0):ix(1, 0) + T] = ar["wear"] * 0.5 * DT
    c[ix(2, 0):ix(2, 0) + T] = ar["wear"] * 0.5 * DT
    c[ix(3, 0):ix(3, 0) + T] = ar["diesel_cost"] * DT
    c[ix(4, 0):ix(4, 0) + T] = ar["pen"] * DT
    Aeq = np.zeros((2 * T, nv)); beq = np.zeros(2 * T)
    for t in range(T):
        Aeq[t, ix(0, t)] = 1; Aeq[t, ix(2, t)] = 1; Aeq[t, ix(3, t)] = 1; Aeq[t, ix(4, t)] = 1
        Aeq[t, ix(1, t)] = -1; Aeq[t, ix(5, t)] = -1; beq[t] = load[t] - pv[t]
        r = T + t
        Aeq[r, 6 * T + t] = 1
        if t > 0:
            Aeq[r, 6 * T + t - 1] = -1; beq[r] = 0
        else:
            beq[r] = s0
        Aeq[r, ix(1, t)] = -ar["eff"] * DT; Aeq[r, ix(2, t)] = DT / ar["eff"]
    bounds = []
    for k in range(6):
        for t in range(T):
            if k == 0: bounds.append((0, ar["gmax"] if up[t] else 0))
            elif k == 1: bounds.append((0, ar["pmax"]))
            elif k == 2: bounds.append((0, ar["pmax"]))
            elif k == 3: bounds.append((0, 0 if up[t] else ar["diesel_kw"]))
            elif k == 4: bounds.append((0, 0 if up[t] else None))
            else: bounds.append((0, None))
    for t in range(T):
        bounds.append((ar["smin"] * ar["cap"], ar["cap"]))
    c[6 * T + T - 1] = -tv(ar)
    r = linprog(c, A_eq=Aeq, b_eq=beq, bounds=bounds, method="highs")
    if r.status != 0:
        return np.nan
    return float(r.fun + tv(ar) * s0)


def run(sites, haz, tag, archs=("battery", "hybrid")):
    names = list(haz["names"])
    strata = stratify({s["name"]: s["reg"] for s in sites})
    rows = []
    for si, s in enumerate(sites):
        if s["name"] not in names:
            continue
        ser, cpos = s["ser"], s["cpos"]
        sel = haz["site"] == names.index(s["name"])
        t0s = haz["t0"][sel]
        if len(t0s) < 48:
            continue
        ho_map = {int(t): i for i, t in enumerate(t0s)}
        ho = haz["ho"][sel].astype(np.float32)
        c = Climatology(tz=TZ, smooth=True).fit(ser.iloc[:cpos]); b1 = ElapsedTimeHazard().fit(ser.iloc[:cpos])
        hcl, _ = clock_tables(c, ser.index, t0s)
        ev = outage_events(ser.iloc[:cpos])
        ev = ev[~ev["left_censored"].astype(bool) & ~ev["right_censored"].astype(bool)]
        mean_d = float(ev["duration_bins"].mean()) if len(ev) else 4.0
        lam = len(outage_events(ser.iloc[:cpos])) / max(float((ser.iloc[:cpos] == 1).sum()), 1.0)
        pmf_b1, pmf_g = dur_pmf_b1(b1), dur_pmf_geom(mean_d)
        a_all = ser.to_numpy()
        load = load_profile(ser.index)
        for an in archs:
            ar = ARCH[an]
            pv = pv_profile(s, ser.index, ar["pv_kwp"])
            cs = np.concatenate([[0.0], np.cumsum(np.maximum(load - pv, 0) * DT)])
            start = cpos + (-cpos) % REPLAN
            day_costs = {p: [] for p in POLICIES}; ors = []
            for d0 in range(start, len(a_all) - 48, 48):
                win = a_all[d0:d0 + 48]
                if np.isnan(win).any() or d0 not in ho_map:
                    continue
                up = win == 1
                jstar = oracle_cost(up, load[d0:d0 + 48], pv[d0:d0 + 48], ar, 0.5 * ar["cap"])
                if not np.isfinite(jstar):
                    continue
                def tgt(policy):
                    def f(j, s_):
                        t = d0 + j
                        if policy == "none": return ar["smin"] * ar["cap"]
                        if policy == "full": return ar["cap"]
                        if t not in ho_map: return ar["smin"] * ar["cap"]
                        i = ho_map[t]
                        if policy == "surv": return reserve(ho[i], pmf_b1, cs, t, ar)
                        if policy == "clim": return reserve(hcl[i], pmf_b1, cs, t, ar)
                        return reserve(np.full(K, lam), pmf_g, cs, t, ar)
                    return f
                for p in POLICIES:
                    day_costs[p].append(simulate(up, load[d0:d0 + 48], pv[d0:d0 + 48], tgt(p), ar, 0.5 * ar["cap"]))
                ors.append(jstar)
            if len(ors) < 30:
                continue
            row = dict(site=s["name"], reg=s["reg"], arch=an, days=len(ors), j_star=float(np.mean(ors)))
            for p in POLICIES:
                row[f"regret_{p}"] = float(np.mean(day_costs[p]) - np.mean(ors))
            rows.append(row)
        if (si + 1) % 20 == 0:
            log(f"  {si + 1}/{len(sites)} sites")
    res = pd.DataFrame(rows)
    if not len(res):
        return res, {}
    res["stratum"] = res.site.map(strata)
    summ = {}
    for an in res.arch.unique():
        for nm, g in [("all", res[res.arch == an])] + [(k, res[(res.arch == an) & (res.stratum == k)]) for k in ("irregular", "regular")]:
            if not len(g):
                continue
            d = dict(n_sites=len(g), j_star_per_day=float(g.j_star.mean()))
            for p in POLICIES:
                b = metrics.bootstrap_ci(g[f"regret_{p}"].tolist()); d[f"regret_{p}"] = dict(mean=b[0], ci=b[1:])
            for a, b_ in (("surv", "clim"), ("surv", "ctmc"), ("clim", "ctmc"), ("surv", "none")):
                diff = (g[f"regret_{a}"] - g[f"regret_{b_}"]).tolist()
                bb = metrics.bootstrap_ci(diff)
                d[f"{a}_minus_{b_}"] = dict(mean=bb[0], ci=bb[1:], share_sites_a_lower=float(np.mean(np.array(diff) < 0)))
            summ[f"{an}/{nm}"] = d
    return res, summ


if __name__ == "__main__":
    pkl, devices_csv, tag = sys.argv[1:4]
    sites, start, end = load_sites(pkl, devices_csv)
    attach_weather(sites, start, end)
    z = np.load(f"data/derived/{tag}_m2_test_hazards.npz", allow_pickle=False)
    haz = {k: z[k] for k in z.files}
    log(f"{len(sites)} eligible sites, hazards for {len(set(haz['site'].tolist()))} sites")
    res, summ = run(sites, haz, tag)
    os.makedirs("docs/results", exist_ok=True)
    res.to_csv(f"docs/results/{tag}_e9_sites.csv", index=False)
    json.dump(summ, open(f"docs/results/{tag}_e9_summary.json", "w"), indent=2)
    for k, d in summ.items():
        log(f"{k}: n={d['n_sites']} J*={d['j_star_per_day']:.2f}/day  " + "  ".join(f"{p}={d[f'regret_{p}']['mean']:.3f}" for p in POLICIES)
            + f"  surv-clim={d['surv_minus_clim']['mean']:+.4f} {tuple(round(x, 4) for x in d['surv_minus_clim']['ci'])}"
            + f"  surv-ctmc={d['surv_minus_ctmc']['mean']:+.4f} {tuple(round(x, 4) for x in d['surv_minus_ctmc']['ci'])}")
