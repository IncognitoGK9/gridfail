#!/usr/bin/env python3
"""E5 weather ablation: the same pooled model with and without weather inputs (decision D36).
Usage: python experiments/e5_weather.py <bins.pkl> <devices.csv> <tag>
Both arms use config C (hidden 128, dropout 0.1, outage-history features). Each arm: early stopping on the
validation block, final fit on train + validation for the chosen epochs, scored once on the test block.
Weather: Open-Meteo archive (ERA5) at the 0.25 degree cell of each site, cached in data/cache/weather.
Writes docs/results/<tag>_e5_sites.csv, docs/results/<tag>_e5_summary.json and appends to docs/tuning-log.md."""
import gc, json, os, sys
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, pandas as pd, torch

from e1_e3 import TZ, K
from e3b import L, log, prep, with_priors, score, summarize
from gridfail import metrics
from gridfail.baselines import Climatology
from gridfail.events import outage_events
from gridfail.features.weather import get_weather, grid_cell, weather_features, WX_DIM
from gridfail.survival.data import concat
from gridfail.survival.model import HazardNet, fit, mean_nll, predict_hazards

ARMS = [dict(name="C no weather", wx=False), dict(name="W weather", wx=True)]
CFG = dict(hidden=128, lr=1e-3, wd=1e-4, drop=0.1)


def load_sites(pkl, devices_csv, need_coords=True):
    df = pd.read_pickle(pkl)
    dev = pd.read_csv(devices_csv, index_col=0)
    dev.index = dev.index.astype(str)
    start, end = df.index[0].date(), df.index[-1].date()
    sites = []
    for c in df.columns:
        if need_coords and (str(c) not in dev.index or not np.isfinite(dev.loc[str(c), "lat"])):
            continue
        ser = df[c].loc[df[c].first_valid_index():df[c].last_valid_index()]
        p = prep(c, ser)
        if p:
            if str(c) in dev.index:
                r = dev.loc[str(c)]
                p.update(lat=float(r["lat"]), lon=float(r["lon"]), district=r.get("district"))
            p["idx"] = len(sites); sites.append(p)
    del df
    maxs = int(os.environ.get("GRIDFAIL_MAXSITES", "0"))
    if maxs and len(sites) > maxs:
        pick = sorted(np.random.default_rng(0).choice(len(sites), maxs, replace=False))
        sites = [sites[i] for i in pick]
        for i, s_ in enumerate(sites):
            s_["idx"] = i
    return sites, start, end


def attach_weather(sites, start, end):
    cells = sorted({grid_cell(s["lat"], s["lon"]) for s in sites})
    log(f"weather: {len(cells)} grid cells, {start} to {end}")
    wx = {}
    for i, c in enumerate(cells):
        wx[c] = get_weather(c[0], c[1], start, end)
        log(f"  cell {i+1}/{len(cells)} {c}: {len(wx[c])} hours")
    for s in sites:
        s["wx"] = wx[grid_cell(s["lat"], s["lon"])]


def samples(site, fit_end, kw):
    s, _, _ = with_priors(site, fit_end, kw)
    s.weather = weather_features(site["wx"], site["ser"].index[s.t0])
    return s


def extras(sites, key):
    out = {}
    for s in sites:
        tr = s["ser"].iloc[:s[key]]
        out[s["idx"]] = dict(c_raw=Climatology(tz=TZ).fit(tr), h_const=len(outage_events(tr)) / max(float((tr == 1).sum()), 1))
    return out


def net(n, wx):
    torch.manual_seed(0)
    return HazardNet(n_sites=n, K=K, L=L, hidden=CFG["hidden"], zero_init_heads=True, dropout=CFG["drop"], hfeat=True,
                     weather_dim=WX_DIM if wx else 0)


if __name__ == "__main__":
    pkl, devices_csv, tag = sys.argv[1:4]
    STR = int(os.environ.get("GRIDFAIL_STRIDE", "4")); TSTR = int(os.environ.get("GRIDFAIL_TEST_STRIDE", "1"))
    sites, start, end = load_sites(pkl, devices_csv)
    log(f"{len(sites)} eligible sites with coordinates")
    attach_weather(sites, start, end)
    S_tr = concat([samples(s, s["vpos"], dict(stride=STR, t_to=s["vpos"] - K)) for s in sites])
    S_va = concat([samples(s, s["vpos"], dict(stride=2, t_from=s["vpos"], t_to=s["cpos"] - K)) for s in sites])
    ex_va = extras(sites, "vpos")
    log(f"train samples {len(S_tr)}, validation samples {len(S_va)}")
    tuning = []
    for arm in ARMS:
        m = net(len(sites), arm["wx"])
        fit(m, S_tr, epochs=12, lr=CFG["lr"], batch=512, weight_decay=CFG["wd"], val=S_va, patience=2, log=log)
        nl = mean_nll(m, S_va); ho, hd = predict_hazards(m, S_va)
        sc = summarize(score(S_va, ho, hd, sites, ex_va))[0]["all"]
        arm["epochs"] = m.best_epoch
        row = dict(config=arm["name"], epochs=m.best_epoch, val_nll_onset=nl["onset"], val_nll_dur=nl["duration"],
                   val_bss_vs_b0_median=sc["bss_vs_b0_median"], val_crps_gain_median=sc["crps_gain_median"])
        tuning.append(row); log(json.dumps(row))
    del S_tr, S_va, m; gc.collect()
    S_tr = concat([samples(s, s["cpos"], dict(stride=STR, t_to=s["cpos"] - K)) for s in sites])
    S_te = concat([samples(s, s["cpos"], dict(stride=TSTR, t_from=s["cpos"])) for s in sites])
    ex_te = extras(sites, "cpos")
    summ, per = {}, None
    for arm in ARMS:
        m = net(len(sites), arm["wx"])
        fit(m, S_tr, epochs=arm["epochs"], lr=CFG["lr"], batch=512, weight_decay=CFG["wd"])
        ho, hd = predict_hazards(m, S_te)
        sm, res = summarize(score(S_te, ho, hd, sites, ex_te))
        key = "wx" if arm["wx"] else "base"
        summ[arm["name"]] = sm
        cols = res[["site", "reg", "stratum", "bss_m_vs_b0", "crps_gain"]].rename(columns={"bss_m_vs_b0": f"bss_{key}", "crps_gain": f"crps_gain_{key}"})
        per = cols if per is None else per.merge(cols[["site", f"bss_{key}", f"crps_gain_{key}"]], on="site")
        log(f"{arm['name']}: test onset BSS median {sm['all']['bss_vs_b0_median']:.4f}, duration CRPS gain mean {sm['all']['crps_gain_mean']:.4f}")
    per["d_bss"] = per.bss_wx - per.bss_base; per["d_crps_gain"] = per.crps_gain_wx - per.crps_gain_base
    diff = {}
    for nm, g in [("all", per)] + [(k, per[per.stratum == k]) for k in ("irregular", "regular")]:
        if len(g):
            b, c = metrics.bootstrap_ci(g.d_bss.tolist()), metrics.bootstrap_ci(g.d_crps_gain.tolist())
            diff[nm] = dict(n_sites=len(g), d_bss_mean=b[0], d_bss_ci=b[1:], d_bss_median=float(g.d_bss.median()),
                            d_crps_gain_mean=c[0], d_crps_gain_ci=c[1:], d_crps_gain_median=float(g.d_crps_gain.median()))
    os.makedirs("docs/results", exist_ok=True)
    per.to_csv(f"docs/results/{tag}_e5_sites.csv", index=False)
    json.dump(dict(config=CFG, stride=STR, test_stride=TSTR, tuning=tuning, test=summ, weather_minus_base=diff),
              open(f"docs/results/{tag}_e5_summary.json", "w"), indent=2)
    with open("docs/tuning-log.md", "a") as f:
        f.write(f"\n## {tag}, E5 weather ablation, {pd.Timestamp.now():%Y-%m-%d %H:%M}\nBoth arms config C (h128, dropout 0.1, history features); stride {STR}, test stride {TSTR}; {len(sites)} sites.\n\n| arm | epochs | val NLL onset | val NLL dur | val BSS vs B0 (median) | val CRPS gain |\n|---|---|---|---|---|---|\n")
        for r in tuning:
            f.write(f"| {r['config']} | {r['epochs']} | {r['val_nll_onset']:.4f} | {r['val_nll_dur']:.4f} | {r['val_bss_vs_b0_median']:.3f} | {r['val_crps_gain_median']:.3f} |\n")
        f.write(f"\nTest results: docs/results/{tag}_e5_summary.json\n")
    log(json.dumps(dict(test={k: {s_: {x: v[s_][x] for x in ('n_sites', 'bss_vs_b0_median', 'share_bss_vs_b0_ge_0_10', 'crps_gain_mean', 'crps_gain_median')} for s_ in v} for k, v in summ.items()}, weather_minus_base=diff), indent=1))
