#!/usr/bin/env python3
"""E1 statistics, E2 baselines, E3 M1 per site, on one ESMI state (temporal split, last 6 months held out).
Usage: python experiments/e1_e3.py <bins.pkl> <tag> [max_sites]
Writes docs/results/<tag>_sites.csv and docs/results/<tag>_summary.json"""
import json, sys, time, os
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from gridfail import metrics
from gridfail.baselines import Climatology, ElapsedTimeHazard
from gridfail.events import completeness_filter, outage_events
from gridfail.regularity import regularity_index, stratify
from gridfail.splits import temporal_cutoff
from gridfail.survival.data import build_samples
from gridfail.survival.model import HazardNet, fit, predict_hazards

TZ = os.environ.get("GRIDFAIL_TZ", "Asia/Kolkata")
K, L, H = 48, 96, 12
MIN_TRAIN_OUT, MIN_TEST_OUT = 30, 10


def clock_tables(c: Climatology, index: pd.DatetimeIndex, t0: np.ndarray):
    """Vectorised B0 hazards (N,K) for origins t0: table value at (dow, half-hour) of target bin t0+j."""
    n = len(index)
    ext = pd.date_range(index[0], periods=n + K + 1, freq="30min").tz_convert(TZ)
    dow, hod = ext.dayofweek.to_numpy(), (ext.hour * 60 + ext.minute).to_numpy() // 30
    j = np.arange(1, K + 1)[None, :]
    idx = t0[:, None] + j
    return c.onset[dow[idx], hod[idx]], c.rest[dow[idx], hod[idx]]


def one_site(args):
    name, ser, seed = args
    t = time.time()
    ser, rep = completeness_filter(ser)
    valid = ser.dropna()
    if len(valid) < 48 * 120:
        return dict(site=name, status="too_short")
    ser = ser[valid.index[0]:valid.index[-1]]
    cut = temporal_cutoff(ser, 6)
    cpos = int(ser.index.searchsorted(cut))
    tr, te = ser.iloc[:cpos], ser.iloc[cpos:]
    ev_tr, ev_te = outage_events(tr), outage_events(te)
    row = dict(site=name, n_months=rep["n_months"], n_dropped_months=rep["n_dropped"],
               train_bins=int(tr.notna().sum()), test_bins=int(te.notna().sum()),
               train_outages=len(ev_tr), test_outages=len(ev_te),
               outages_per_day=len(outage_events(ser)) / max(ser.notna().sum() / 48, 1),
               mean_dur_bins=float(outage_events(ser)["duration_bins"].mean()) if len(outage_events(ser)) else np.nan,
               regularity=regularity_index(tr))
    if len(ev_tr) < MIN_TRAIN_OUT or len(ev_te) < MIN_TEST_OUT:
        row["status"] = "too_few_outages"
        return row
    c = Climatology(tz=TZ).fit(tr)
    b1 = ElapsedTimeHazard().fit(tr)
    s_tr = build_samples(ser, K=K, L=L, tz=TZ, stride=2, t_to=cpos - K)
    s_te = build_samples(ser, K=K, L=L, tz=TZ, stride=1, t_from=cpos)
    up, dn = s_te.state == 0, s_te.state == 1
    if up.sum() < 200 or dn.sum() < 20:
        row["status"] = "too_few_test_samples"
        return row
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    m = HazardNet(n_sites=1, K=K, L=L)
    fit(m, s_tr, epochs=8, batch=256, seed=seed)
    ho, hd = predict_hazards(m, s_te)
    h0, _ = clock_tables(c, ser.index, s_te.t0)
    # onset, 6 h window
    y, ok = metrics.within_h(s_te.T[up], s_te.E[up], H)
    pm = metrics.cum_event_prob(ho[up], H)[ok]
    p0 = metrics.cum_event_prob(h0[up], H)[ok]
    up_bins = float((tr == 1).sum())
    h_const = len(ev_tr) / max(up_bins, 1.0)          # constant onset hazard from the training period
    pc = np.full(ok.sum(), 1 - (1 - h_const) ** H)
    row.update(onset_n=int(ok.sum()), onset_events=int(y[ok].sum()),
               brier_m=metrics.brier(pm, y[ok]), brier_b0=metrics.brier(p0, y[ok]), brier_const=metrics.brier(pc, y[ok]),
               bss_m_vs_const=metrics.bss(pm, y[ok], pc),
               bss_b0_vs_const=metrics.bss(p0, y[ok], pc), bss_m_vs_b0=metrics.bss(pm, y[ok], p0))
    # duration
    ages = s_te.age[dn]
    r_b1 = np.minimum(ages[:, None] + np.arange(K)[None, :], b1.cap)
    hb1 = b1.r[r_b1]
    cm = metrics.crps_discrete(hd[dn], s_te.T[dn], s_te.E[dn])
    cb = metrics.crps_discrete(hb1, s_te.T[dn], s_te.E[dn])
    row.update(dur_n=int(dn.sum()), crps_m=cm, crps_b1=cb, crps_gain=1 - cm / cb)
    row["status"] = "ok"
    row["secs"] = time.time() - t
    return row


if __name__ == "__main__":
    pkl, tag = sys.argv[1], sys.argv[2]
    maxs = int(sys.argv[3]) if len(sys.argv) > 3 else None
    df = pd.read_pickle(pkl)
    cols = list(df.columns)[:maxs] if maxs else list(df.columns)
    jobs = [(c, df[c].dropna(how="all").loc[df[c].first_valid_index():df[c].last_valid_index()], i) for i, c in enumerate(cols)]
    t0 = time.time()
    with Pool(min(4, os.cpu_count() or 1)) as p:
        rows = []
        for i, r in enumerate(p.imap_unordered(one_site, jobs)):
            rows.append(r)
            if (i + 1) % 10 == 0:
                print(f"{i+1}/{len(jobs)} sites [{time.time()-t0:.0f}s]", flush=True)
    res = pd.DataFrame(rows)
    os.makedirs("docs/results", exist_ok=True)
    ok = res[res["status"] == "ok"].copy()
    strata = stratify(dict(zip(res["site"], res["regularity"])))
    res["stratum"] = res["site"].map(strata)
    res.to_csv(f"docs/results/{tag}_sites.csv", index=False)
    ok["stratum"] = ok["site"].map(strata)
    summ = {"sites_total": len(res), "status_counts": res["status"].value_counts().to_dict(),
            "median_regularity": float(strata.index.size and pd.Series(dict(zip(res.site, res.regularity))).median())}
    for name, g in [("all", ok)] + [(k, ok[ok.stratum == k]) for k in ("irregular", "regular")]:
        if len(g) == 0:
            continue
        m, lo, hi = metrics.bootstrap_ci(g["bss_m_vs_b0"].tolist())
        gm, glo, ghi = metrics.bootstrap_ci(g["crps_gain"].tolist())
        summ[name] = dict(n_sites=len(g), bss_mean=m, bss_ci=[lo, hi], bss_median=float(g["bss_m_vs_b0"].median()),
                          share_bss_ge_0_10=float((g["bss_m_vs_b0"] >= 0.10).mean()),
                          share_bss_ge_0_05=float((g["bss_m_vs_b0"] >= 0.05).mean()),
                          b0_vs_const_bss_median=float(g["bss_b0_vs_const"].median()), m_vs_const_bss_median=float(g["bss_m_vs_const"].median()),
                          crps_gain_mean=gm, crps_gain_ci=[glo, ghi], crps_gain_median=float(g["crps_gain"].median()),
                          share_crps_gain_ge_0_10=float((g["crps_gain"] >= 0.10).mean()))
    json.dump(summ, open(f"docs/results/{tag}_summary.json", "w"), indent=2)
    print(json.dumps(summ, indent=2))
