#!/usr/bin/env python3
"""E6 baselines B2-B4 and E10 calibration on one source (decisions D41-D43).
Usage: python experiments/e6_e10.py <bins.pkl> <devices.csv> <tag>
Environment: GRIDFAIL_TZ, GRIDFAIL_STRIDE (default 4), GRIDFAIL_TEST_STRIDE (default 1), GRIDFAIL_MAXSITES,
             GRIDFAIL_B4=1 to run Chronos-2 (B4) on GRIDFAIL_B4_SITES sites (default 40), origins every
             GRIDFAIL_B4_STRIDE bins (default 48).

Protocol (same as E3b/E5): train / validation (2 months) / test (last 6 months of each site). Every model is early-
stopped on validation and refit on train + validation for the chosen epochs or rounds; the test block is scored once.
  M2   the pooled survival network, config C without weather (the model of record).
  B2   LightGBM, weather only (16 weather numbers + clock): tests whether weather-driven methods transfer.
  B3   LightGBM on site history (8 outage-history numbers), clock, smoothed-climatology probability and weather.
  B4   Chronos-2 zero-shot on the 0/1 availability window (the same 96 bins the network sees); its score is the
       largest forecast down-probability within 6 h, recalibrated by a logistic fit on validation origins.
B2-B4 are binary classifiers of 'failure within 6 h' from up origins, scored by BSS against B0 as in Table II
(deviation: they have no duration head). E10: reliability of the 6 h onset probability and of the 2 h duration
probability (pooled over sites, by stratum), and onset BSS by horizon 1-6 h.
Writes docs/results/<tag>_e6_sites.csv, <tag>_e6_summary.json, <tag>_e10_reliability.csv, <tag>_e10_horizon.csv."""
import gc, json, os, sys, faulthandler
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # D47/D49: torch + lightgbm in one process segfault on macOS; boosting runs in gbm_worker.py
import signal; faulthandler.register(signal.SIGUSR1, all_threads=True)   # run_all.sh sends SIGUSR1 to a silent job: stack goes to its log
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, pandas as pd, torch

from e1_e3 import clock_tables, TZ, K, H
from e3b import L, log
from e5_weather import load_sites, attach_weather, samples, extras, net, CFG
from gridfail import metrics
from gridfail.regularity import stratify
from gridfail.survival.data import concat
from gridfail.survival.model import fit, mean_nll, predict_hazards, history_features

HORIZONS = [2, 4, 6, 8, 10, 12]        # bins; 1 h ... 6 h
GBM = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.8,
           bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=0, num_threads=int(os.environ.get("GRIDFAIL_GBM_THREADS", "1")))
sigmoid = lambda x: 1.0 / (1.0 + np.exp(-x))


def hist_feats(S, chunk=100000):
    out = [history_features(torch.as_tensor(S.hist[i:i + chunk])).numpy() for i in range(0, len(S), chunk)]
    return np.concatenate(out)


def design(S, kind):
    """Feature matrix and target for the 6 h onset classifiers, up origins whose outcome is scoreable."""
    up = S.state == 0
    y, ok = metrics.within_h(S.T, S.E, H)
    m = up & ok
    cal, wx = S.cal[m], S.weather[m]
    if kind == "B2":
        X = np.hstack([cal, wx])
    else:
        p6 = metrics.cum_event_prob(sigmoid(S.prior_o[m]), H)[:, None]
        X = np.hstack([cal, hist_feats(S.subset(m)), p6, wx])
    return X.astype(np.float32), y[m], m


def gbm_call(mode, **arrs):
    """Run experiments/gbm_worker.py in a separate process; LightGBM first, scikit-learn if LightGBM crashes."""
    import subprocess, tempfile
    with tempfile.TemporaryDirectory() as td:
        fin, fout = os.path.join(td, "in.npz"), os.path.join(td, "out.npz")
        for backend in ("lightgbm", "sklearn"):
            np.savez(fin, mode=mode, backend=backend, params=json.dumps({k: v for k, v in GBM.items()}), **arrs)
            r = subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "gbm_worker.py"), fin, fout],
                               capture_output=True, text=True)
            if r.returncode == 0:
                log(f"  boosting ({mode}) done with {backend}")
                return np.load(fout)
            log(f"  boosting ({mode}) with {backend} failed (exit {r.returncode}): {r.stderr[-300:]}")
    raise RuntimeError("both boosting backends failed")


def fit_gbm(Xtr, ytr, Xva, yva):
    return int(gbm_call("fit", Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva)["rounds"])


def final_gbm(Xtr, ytr, rounds):
    return (Xtr, ytr, rounds)


def predict_gbm(spec, X):
    Xtr, ytr, rounds = spec
    return gbm_call("final", Xtr=Xtr, ytr=ytr, rounds=rounds, Xte=X)["pred"]


def reliability(p, y, nb=10):
    """Equal-count bins of predicted probability: rows (p_mean, y_mean, n) and expected calibration error."""
    o = np.argsort(p)
    rows, ece = [], 0.0
    for i, idx in enumerate(np.array_split(o, nb)):
        if len(idx):
            rows.append((i, float(p[idx].mean()), float(y[idx].mean()), int(len(idx))))
            ece += len(idx) / len(p) * abs(p[idx].mean() - y[idx].mean())
    return rows, float(ece)


def chronos_scores(S, idx_sel, pipe_fn):
    """Largest forecast down-probability within 6 h for the selected origins (context = the 96-bin window)."""
    ctx = []
    for i in idx_sel:
        a = S.hist[i, 0].astype(np.float32).copy()
        a[S.hist[i, 1] == 0] = np.nan
        ctx.append(a)
    mean_up = pipe_fn(ctx, H)                    # (n, H) forecast mean of availability
    return np.clip(1.0 - mean_up, 0, 1).max(1)


def make_chronos():
    import torch as _t
    from chronos import Chronos2Pipeline
    pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
    def fn(ctx, horizon, bs=64):
        out = []
        for i in range(0, len(ctx), bs):
            preds = pipe.predict([_t.tensor(c) for c in ctx[i:i + bs]], prediction_length=horizon)
            for p in preds:                      # (variates, quantiles, horizon) -> mean over quantiles
                out.append(p.float().mean(1)[0].numpy())
        return np.stack(out)
    return fn


def run(sites, tag, STR, TSTR, b4=False, b4_sites=40, b4_stride=48, pipe_fn=None):
    S_tr = concat([samples(s, s["vpos"], dict(stride=STR, t_to=s["vpos"] - K)) for s in sites])
    S_va = concat([samples(s, s["vpos"], dict(stride=2, t_from=s["vpos"], t_to=s["cpos"] - K)) for s in sites])
    log(f"train samples {len(S_tr)}, validation samples {len(S_va)}")
    # ---- choose epochs / rounds on validation
    m = net(len(sites), False)
    fit(m, S_tr, epochs=12, lr=CFG["lr"], batch=512, weight_decay=CFG["wd"], val=S_va, patience=2, log=log)
    ep = m.best_epoch
    log(f"early stop: best epoch {ep}; building B2/B3 designs")
    rounds, designs_va = {}, {}
    for kind in ("B2", "B3"):
        Xtr, ytr, _ = design(S_tr, kind); Xva, yva, _ = design(S_va, kind)
        log(f"{kind}: design built {Xtr.shape}; fitting LightGBM")
        rounds[kind] = fit_gbm(Xtr, ytr, Xva, yva)
        log(f"{kind}: {rounds[kind]} rounds, {Xtr.shape[1]} features, {len(ytr)} train rows")
    b4_cal = None
    if b4:
        sel_sites = sorted(np.random.default_rng(1).choice(len(sites), min(b4_sites, len(sites)), replace=False))
        up = S_va.state == 0
        y, ok = metrics.within_h(S_va.T, S_va.E, H)
        pick = np.where(up & ok & np.isin(S_va.site, sel_sites))[0][::max(b4_stride // 2, 1)]
        raw = chronos_scores(S_va, pick, pipe_fn)
        from sklearn.linear_model import LogisticRegression
        z = np.log(np.clip(raw, 1e-3, 1 - 1e-3) / (1 - np.clip(raw, 1e-3, 1 - 1e-3)))[:, None]
        b4_cal = LogisticRegression().fit(z, y[pick])
        log(f"B4 recalibration fitted on {len(pick)} validation origins")
    del S_tr, S_va; gc.collect()
    # ---- final fit on train + validation, score once on test
    S_tr = concat([samples(s, s["cpos"], dict(stride=STR, t_to=s["cpos"] - K)) for s in sites])
    S_te = concat([samples(s, s["cpos"], dict(stride=TSTR, t_from=s["cpos"])) for s in sites])
    ex_te = extras(sites, "cpos")
    log("final refit on train+validation")
    m = net(len(sites), False)
    fit(m, S_tr, epochs=ep, lr=CFG["lr"], batch=512, weight_decay=CFG["wd"], log=log)
    ho, hd = predict_hazards(m, S_te)
    os.makedirs("data/derived", exist_ok=True)       # onset hazards of the model of record, for E9 (dispatch regret)
    np.savez_compressed(f"data/derived/{tag}_m2_test_hazards.npz", t0=S_te.t0, site=S_te.site, state=S_te.state,
                        ho=ho.astype(np.float16), names=np.array([s["name"] for s in sites]))
    gbm = {}
    for kind in ("B2", "B3"):
        Xtr, ytr, _ = design(S_tr, kind)
        gbm[kind] = final_gbm(Xtr, ytr, rounds[kind])
    del S_tr; gc.collect()
    preds = {}
    for kind in ("B2", "B3"):
        X, _, mm = design(S_te, kind)
        p = np.full(len(S_te), np.nan); p[mm] = predict_gbm(gbm[kind], X)
        preds[kind] = p
    # ---- per-site scores
    rows, hrows, pool = [], [], []
    b4_sel = None
    if b4:
        sel_sites = sorted(np.random.default_rng(1).choice(len(sites), min(b4_sites, len(sites)), replace=False))
        up = S_te.state == 0
        _, ok = metrics.within_h(S_te.T, S_te.E, H)
        b4_sel = np.where(up & ok & np.isin(S_te.site, sel_sites))[0][::max(b4_stride // max(TSTR, 1), 1)]
        raw = chronos_scores(S_te, b4_sel, pipe_fn)
        z = np.log(np.clip(raw, 1e-3, 1 - 1e-3) / (1 - np.clip(raw, 1e-3, 1 - 1e-3)))[:, None]
        p4 = np.full(len(S_te), np.nan); p4[b4_sel] = b4_cal.predict_proba(z)[:, 1]
        preds["B4"] = p4
    for idx in np.unique(S_te.site):
        mk = S_te.site == idx
        sub = S_te.subset(mk)
        up, dn = sub.state == 0, sub.state == 1
        if up.sum() < 200 or dn.sum() < 20:
            continue
        site = sites[idx]
        h_raw, _ = clock_tables(ex_te[idx]["c_raw"], site["ser"].index, sub.t0)
        y, ok = metrics.within_h(sub.T[up], sub.E[up], H)
        pr = metrics.cum_event_prob(h_raw[up], H)[ok]
        pm = metrics.cum_event_prob(ho[mk][up], H)[ok]
        row = dict(site=site["name"], reg=site["reg"], onset_n=int(ok.sum()), bss_m2=metrics.bss(pm, y[ok], pr))
        for kind in ("B2", "B3"):
            row[f"bss_{kind.lower()}"] = metrics.bss(preds[kind][mk][up][ok], y[ok], pr)
        if b4:
            q = preds["B4"][mk][up][ok]; has = ~np.isnan(q)
            if has.sum() >= 50:
                row["bss_b4"] = metrics.bss(q[has], y[ok][has], pr[has])
                row["bss_m2_on_b4_origins"] = metrics.bss(pm[has], y[ok][has], pr[has])
                row["bss_b3_on_b4_origins"] = metrics.bss(preds["B3"][mk][up][ok][has], y[ok][has], pr[has])
        rows.append(row)
        for h in HORIZONS:
            yh, okh = metrics.within_h(sub.T[up], sub.E[up], h)
            hrows.append(dict(site=site["name"], h_bins=h,
                              bss_m2=metrics.bss(metrics.cum_event_prob(ho[mk][up], h)[okh], yh[okh],
                                                 metrics.cum_event_prob(h_raw[up], h)[okh])))
        yd, okd = metrics.within_h(sub.T[dn], sub.E[dn], 4)
        cdf_m = metrics.cum_event_prob(hd[mk][dn], 4)[okd]
        pool.append(dict(site=site["name"], p_onset_m2=pm, p_onset_b0=pr, y_onset=y[ok], p_dur=cdf_m, y_dur=yd[okd]))
    res = pd.DataFrame(rows)
    strata = stratify(dict(zip(res.site, res.reg))); res["stratum"] = res.site.map(strata)
    hz = pd.DataFrame(hrows); hz["stratum"] = hz.site.map(strata)
    # ---- summaries
    summ = dict(n_sites=len(res), rounds=rounds, epochs=ep, stride=STR, test_stride=TSTR, by_stratum={})
    cols = [c for c in ("bss_m2", "bss_b2", "bss_b3", "bss_b4", "bss_m2_on_b4_origins", "bss_b3_on_b4_origins") if c in res]
    for nm, g in [("all", res)] + [(k, res[res.stratum == k]) for k in ("irregular", "regular")]:
        d = {}
        for c in cols:
            v = g[c].dropna()
            if len(v):
                b = metrics.bootstrap_ci(v.tolist())
                d[c] = dict(n=int(len(v)), median=float(v.median()), mean=b[0], ci=b[1:], share_ge_0_10=float((v >= 0.10).mean()))
        for a, b_ in (("bss_m2", "bss_b3"), ("bss_m2", "bss_b2")):
            diff = (g[a] - g[b_]).dropna()
            if len(diff):
                c = metrics.bootstrap_ci(diff.tolist()); d[f"{a}_minus_{b_}"] = dict(mean=c[0], ci=c[1:])
        summ["by_stratum"][nm] = d
    rel = []
    pp = pd.DataFrame(pool); pp["stratum"] = pp.site.map(strata)
    for nm, g in [("all", pp)] + [(k, pp[pp.stratum == k]) for k in ("irregular", "regular")]:
        if not len(g):
            continue
        for kind, pcol, ycol, model in (("onset6h", "p_onset_m2", "y_onset", "M2"), ("onset6h", "p_onset_b0", "y_onset", "B0"),
                                        ("dur2h", "p_dur", "y_dur", "M2")):
            p = np.concatenate(g[pcol].to_list()); yv = np.concatenate(g[ycol].to_list())
            r, ece = reliability(p, yv)
            summ.setdefault("ece", {})[f"{kind}_{model}_{nm}"] = ece
            rel += [dict(kind=kind, model=model, stratum=nm, bin=b, p_mean=pm_, y_mean=ym, n=n) for b, pm_, ym, n in r]
    os.makedirs("docs/results", exist_ok=True)
    res.to_csv(f"docs/results/{tag}_e6_sites.csv", index=False)
    pd.DataFrame(rel).to_csv(f"docs/results/{tag}_e10_reliability.csv", index=False)
    hz.to_csv(f"docs/results/{tag}_e10_horizon.csv", index=False)
    json.dump(summ, open(f"docs/results/{tag}_e6_summary.json", "w"), indent=2)
    with open("docs/tuning-log.md", "a") as f:
        f.write(f"\n## {tag}, E6 baselines and E10 calibration, {pd.Timestamp.now():%Y-%m-%d %H:%M}\n"
                f"M2 config C without weather, {ep} epochs; B2 LightGBM weather-only {rounds['B2']} rounds; B3 LightGBM history+clock+prior+weather "
                f"{rounds['B3']} rounds (params {json.dumps({k: v for k, v in GBM.items() if k != 'num_threads'})}); stride {STR}, test stride {TSTR}; {len(sites)} sites.\n"
                f"Test results: docs/results/{tag}_e6_summary.json\n")
    log(json.dumps({k: {c: {x: v[x] for x in ('n', 'median', 'mean', 'share_ge_0_10') if x in v} for c, v in d.items()} for k, d in summ["by_stratum"].items()}, indent=1))
    return res, summ


if __name__ == "__main__":
    pkl, devices_csv, tag = sys.argv[1:4]
    STR = int(os.environ.get("GRIDFAIL_STRIDE", "4")); TSTR = int(os.environ.get("GRIDFAIL_TEST_STRIDE", "1"))
    sites, start, end = load_sites(pkl, devices_csv)
    log(f"{len(sites)} eligible sites with coordinates")
    attach_weather(sites, start, end)
    b4 = os.environ.get("GRIDFAIL_B4") == "1"
    pipe_fn = None
    if b4:
        try:
            pipe_fn = make_chronos()
        except Exception as e:                      # keep B2, B3 and E10 even if Chronos-2 cannot be loaded
            log(f"B4 skipped: {type(e).__name__}: {e}")
            b4 = False
    run(sites, tag, STR, TSTR, b4=b4, b4_sites=int(os.environ.get("GRIDFAIL_B4_SITES", "40")),
        b4_stride=int(os.environ.get("GRIDFAIL_B4_STRIDE", "48")), pipe_fn=pipe_fn)
