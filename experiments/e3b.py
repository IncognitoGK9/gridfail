#!/usr/bin/env python3
"""E3b: pooled model with prior-residual heads (D30), tuned on a validation block, scored once on the test block.
Usage: python experiments/e3b.py <bins.pkl> <tag>
Protocol: test = last 6 months of each site (untouched until the end); validation = the 2 months before it;
configs chosen by validation NLL; final model retrained on train+validation for the chosen number of epochs."""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, pandas as pd, torch

from e1_e3 import clock_tables, TZ, K, H, MIN_TRAIN_OUT, MIN_TEST_OUT
from gridfail import metrics
from gridfail.baselines import Climatology, ElapsedTimeHazard
from gridfail.events import completeness_filter, outage_events
from gridfail.regularity import regularity_index, stratify
from gridfail.splits import temporal_cutoff
from gridfail.survival.data import build_samples, concat
from gridfail.survival.model import HazardNet, fit, mean_nll, predict_hazards

L = 96
torch.set_num_threads(os.cpu_count() or 2)
logit = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5))).astype(np.float32)
T0 = time.time()
def log(m): print(f"[{time.time()-T0:5.0f}s] {m}", flush=True)


def prep(name, ser):
    ser, rep = completeness_filter(ser)
    valid = ser.dropna()
    if len(valid) < 48 * 120:
        return None
    ser = ser[valid.index[0]:valid.index[-1]]
    cut = temporal_cutoff(ser, 6)
    cpos = int(ser.index.searchsorted(cut))
    vpos = int(ser.index.searchsorted(cut - pd.DateOffset(months=2)))
    if len(outage_events(ser.iloc[:cpos])) < MIN_TRAIN_OUT or len(outage_events(ser.iloc[cpos:])) < MIN_TEST_OUT or vpos < 48 * 60:
        return None
    return dict(name=name, ser=ser, cpos=cpos, vpos=vpos, reg=regularity_index(ser.iloc[:cpos]))


def with_priors(site, fit_end, kw):
    """Fit B0s and B1 on ser[:fit_end]; build samples and attach prior logits."""
    ser = site["ser"]
    c = Climatology(tz=TZ, smooth=True).fit(ser.iloc[:fit_end])
    b1 = ElapsedTimeHazard().fit(ser.iloc[:fit_end])
    s = build_samples(ser, K=K, L=L, tz=TZ, site=site["idx"], **kw)
    ho, _ = clock_tables(c, ser.index, s.t0)
    hb1 = b1.r[np.minimum(s.age[:, None] + np.arange(K)[None, :], b1.cap)]
    s.prior_o, s.prior_d = logit(ho), logit(hb1)
    return s, c, b1


def score(s, ho, hd, sites, extra):
    """Per-site metrics. extra[idx] = dict(c_raw, h_const)."""
    rows = []
    for idx in np.unique(s.site):
        m = s.site == idx
        sub = s.subset(m); hoi, hdi = ho[m], hd[m]
        up, dn = sub.state == 0, sub.state == 1
        if up.sum() < 200 or dn.sum() < 20:
            continue
        y, ok = metrics.within_h(sub.T[up], sub.E[up], H)
        pm = metrics.cum_event_prob(hoi[up], H)[ok]
        ps = metrics.cum_event_prob(1 / (1 + np.exp(-sub.prior_o[up])), H)[ok]
        site = sites[idx]
        h_raw, _ = clock_tables(extra[idx]["c_raw"], site["ser"].index, sub.t0)
        pr = metrics.cum_event_prob(h_raw[up], H)[ok]
        pc = np.full(ok.sum(), 1 - (1 - extra[idx]["h_const"]) ** H)
        hb1 = 1 / (1 + np.exp(-sub.prior_d[dn]))
        cm = metrics.crps_discrete(hdi[dn], sub.T[dn], sub.E[dn]); cb = metrics.crps_discrete(hb1, sub.T[dn], sub.E[dn])
        rows.append(dict(site=site["name"], reg=site["reg"], onset_n=int(ok.sum()), onset_events=int(y[ok].sum()),
                         bss_m_vs_b0=metrics.bss(pm, y[ok], pr), bss_m_vs_b0s=metrics.bss(pm, y[ok], ps),
                         bss_m_vs_const=metrics.bss(pm, y[ok], pc), bss_b0s_vs_const=metrics.bss(ps, y[ok], pc),
                         bss_b0_vs_const=metrics.bss(pr, y[ok], pc), dur_n=int(dn.sum()),
                         crps_m=cm, crps_b1=cb, crps_gain=1 - cm / cb))
    return pd.DataFrame(rows)


def summarize(res):
    strata = stratify(dict(zip(res.site, res.reg))); res = res.copy(); res["stratum"] = res.site.map(strata)
    out = {}
    for nm, g in [("all", res)] + [(k, res[res.stratum == k]) for k in ("irregular", "regular")]:
        if not len(g): continue
        b = metrics.bootstrap_ci(g.bss_m_vs_b0.tolist()); c = metrics.bootstrap_ci(g.crps_gain.tolist())
        out[nm] = dict(n_sites=len(g), bss_vs_b0_median=float(g.bss_m_vs_b0.median()), bss_vs_b0_mean=b[0], bss_vs_b0_ci=b[1:],
                       share_bss_vs_b0_ge_0_10=float((g.bss_m_vs_b0 >= .10).mean()), share_bss_vs_b0_ge_0_05=float((g.bss_m_vs_b0 >= .05).mean()),
                       bss_vs_b0s_median=float(g.bss_m_vs_b0s.median()), share_bss_vs_b0s_ge_0_10=float((g.bss_m_vs_b0s >= .10).mean()),
                       bss_vs_const_median=float(g.bss_m_vs_const.median()), b0_vs_const_median=float(g.bss_b0_vs_const.median()),
                       b0s_vs_const_median=float(g.bss_b0s_vs_const.median()),
                       crps_gain_median=float(g.crps_gain.median()), crps_gain_mean=c[0], crps_gain_ci=c[1:],
                       share_crps_gain_ge_0_10=float((g.crps_gain >= .10).mean()))
    return out, res


if __name__ == "__main__":
    pkl, tag = sys.argv[1], sys.argv[2]
    df = pd.read_pickle(pkl)
    sites = []
    for c in df.columns:
        ser = df[c].loc[df[c].first_valid_index():df[c].last_valid_index()]
        p = prep(c, ser)
        if p: p["idx"] = len(sites); sites.append(p)
    log(f"{len(sites)} eligible sites")
    del df
    maxs = int(os.environ.get("GRIDFAIL_MAXSITES", "0"))
    if maxs and len(sites) > maxs:      # deterministic random subset keeps memory bounded (D32)
        pick = sorted(np.random.default_rng(0).choice(len(sites), maxs, replace=False))
        sites = [sites[i] for i in pick]
        for i, s_ in enumerate(sites):
            s_["idx"] = i
        log(f"using a random subset of {maxs} sites")
    STR = int(os.environ.get("GRIDFAIL_STRIDE", "4"))
    # ---- tuning on validation block
    kw_tr = lambda s: dict(stride=STR, t_to=s["vpos"] - K)
    kw_va = lambda s: dict(stride=2, t_from=s["vpos"], t_to=s["cpos"] - K)
    tr, va, extra_va = [], [], {}
    for s in sites:
        a, c, b1 = with_priors(s, s["vpos"], kw_tr(s)); tr.append(a)
        b, _, _ = with_priors(s, s["vpos"], kw_va(s)); va.append(b)
        up_bins = float((s["ser"].iloc[:s["vpos"]] == 1).sum())
        extra_va[s["idx"]] = dict(c_raw=Climatology(tz=TZ).fit(s["ser"].iloc[:s["vpos"]]),
                                  h_const=len(outage_events(s["ser"].iloc[:s["vpos"]])) / max(up_bins, 1))
    S_tr, S_va = concat(tr), concat(va)
    log(f"train samples {len(S_tr)}, validation samples {len(S_va)}")
    configs = [dict(name="A h64 lr2e-3 wd1e-5", hidden=64, lr=2e-3, wd=1e-5, drop=0.0, hf=False),
               dict(name="B h128 lr1e-3 wd1e-4 drop0.1", hidden=128, lr=1e-3, wd=1e-4, drop=0.1, hf=False),
               dict(name="C h128 +history feats", hidden=128, lr=1e-3, wd=1e-4, drop=0.1, hf=True)]
    tuning, best = [], {}
    for cfg in configs:
        torch.manual_seed(0)
        m = HazardNet(n_sites=len(sites), K=K, L=L, hidden=cfg["hidden"], zero_init_heads=True, dropout=cfg["drop"], hfeat=cfg["hf"])
        fit(m, S_tr, epochs=12, lr=cfg["lr"], batch=512, weight_decay=cfg["wd"], val=S_va, patience=2, log=log)
        nl = mean_nll(m, S_va); ho, hd = predict_hazards(m, S_va)
        sc = summarize(score(S_va, ho, hd, sites, extra_va))[0]["all"]
        # prior-only validation NLL for reference (heads at zero)
        m0 = HazardNet(n_sites=len(sites), K=K, L=L, hidden=cfg["hidden"], zero_init_heads=True, hfeat=cfg["hf"]); n0 = mean_nll(m0, S_va)
        row = dict(config=cfg["name"], epochs=m.best_epoch, val_nll_onset=nl["onset"], val_nll_dur=nl["duration"],
                   prior_nll_onset=n0["onset"], prior_nll_dur=n0["duration"], val_bss_vs_b0_median=sc["bss_vs_b0_median"],
                   val_bss_vs_b0s_median=sc["bss_vs_b0s_median"], val_crps_gain_median=sc["crps_gain_median"])
        tuning.append(row); log(json.dumps(row))
        for h in ("onset", "duration"):
            if h not in best or nl[h] < best[h][0]:
                best[h] = (nl[h], cfg, m.best_epoch)
    log("chosen: " + "; ".join(f"{h}: {best[h][1]['name']} {best[h][2]}ep" for h in best))
    # ---- final: train+validation, evaluate on the untouched test block
    import gc; del S_tr, S_va, tr, va, m; gc.collect()
    tr, te, extra_te = [], [], {}
    for s in sites:
        a, c, b1 = with_priors(s, s["cpos"], dict(stride=STR, t_to=s["cpos"] - K)); tr.append(a)
        b, _, _ = with_priors(s, s["cpos"], dict(stride=int(os.environ.get("GRIDFAIL_TEST_STRIDE", "1")), t_from=s["cpos"])); te.append(b)
        up_bins = float((s["ser"].iloc[:s["cpos"]] == 1).sum())
        extra_te[s["idx"]] = dict(c_raw=Climatology(tz=TZ).fit(s["ser"].iloc[:s["cpos"]]),
                                  h_const=len(outage_events(s["ser"].iloc[:s["cpos"]])) / max(up_bins, 1))
    S_tr, S_te = concat(tr), concat(te)
    outs = {}
    for h in ("onset", "duration"):      # per-head config selection (D34), each final fit on train+validation
        _, cfg_h, ep_h = best[h]
        key = (cfg_h["name"], ep_h)
        if key not in outs:
            torch.manual_seed(0)
            m = HazardNet(n_sites=len(sites), K=K, L=L, hidden=cfg_h["hidden"], zero_init_heads=True, dropout=cfg_h["drop"], hfeat=cfg_h["hf"])
            fit(m, S_tr, epochs=ep_h, lr=cfg_h["lr"], batch=512, weight_decay=cfg_h["wd"])
            outs[key] = predict_hazards(m, S_te)
        outs[h] = outs[key]
    ho, hd = outs["onset"][0], outs["duration"][1]
    cfg = {h: best[h][1] for h in best}; ep = {h: best[h][2] for h in best}
    summ, res = summarize(score(S_te, ho, hd, sites, extra_te))
    os.makedirs("docs/results", exist_ok=True)
    res.to_csv(f"docs/results/{tag}_m2_sites.csv", index=False)
    json.dump(dict(chosen=cfg, epochs=ep, tuning=tuning, test=summ), open(f"docs/results/{tag}_m2_summary.json", "w"), indent=2)
    with open("docs/tuning-log.md", "a") as f:
        f.write(f"\n## {tag}, E3b, {pd.Timestamp.now():%Y-%m-%d %H:%M}\nValidation = 2 months before the test block; test untouched until the final fit.\n\n| config | epochs | val NLL onset | val NLL dur | prior-only NLL onset | prior-only NLL dur | val BSS vs B0 (median) | val BSS vs B0s | val CRPS gain |\n|---|---|---|---|---|---|---|---|---|\n")
        for r in tuning:
            f.write(f"| {r['config']} | {r['epochs']} | {r['val_nll_onset']:.4f} | {r['val_nll_dur']:.4f} | {r['prior_nll_onset']:.4f} | {r['prior_nll_dur']:.4f} | {r['val_bss_vs_b0_median']:.3f} | {r['val_bss_vs_b0s_median']:.3f} | {r['val_crps_gain_median']:.3f} |\n")
        f.write(f"\nChosen: {', '.join(h+': '+cfg[h]['name']+' '+str(ep[h])+'ep' for h in cfg)}. Test results: docs/results/{tag}_m2_summary.json\n")
    log(json.dumps(summ, indent=1))
