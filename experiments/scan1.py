import sys, numpy as np, pandas as pd
pkl, dev, tz, tag = sys.argv[1:5]
df = pd.read_pickle(pkl); dv = pd.read_csv(dev, index_col=0)
if df.index.tz is None: df.index = df.index.tz_localize("UTC")
hr = df.index.tz_convert(tz).hour.to_numpy()
rows = []; allev = []
for c in df.columns:
    a = df[c].to_numpy(float); ok = ~np.isnan(a)
    if ok.sum() < 48 * 120: continue
    d = (a == 0); n = len(a); i = 0; ev = []
    while i < n:
        if d[i]:
            j = i
            while j < n and d[j]: j += 1
            if i > 0 and j < n and ok[i - 1] and ok[j] and a[i - 1] == 1: ev.append((i, j - i))
            i = j
        else: i += 1
    if len(ev) < 10: continue
    dur = np.array([e[1] for e in ev]) / 2.0; st = np.array([e[0] for e in ev])
    prev_end = np.r_[0, [e[0] + e[1] for e in ev][:-1]]; up_before = (st - prev_end) / 2.0
    tot = dur.sum(); r = dict(site=c, avail=a[ok].mean(), days=ok.sum() / 48, ev_per_day=len(ev) / (ok.sum() / 48), med_h=np.median(dur), p90_h=np.percentile(dur, 90),
        share_gt4h=dur[dur > 4].sum() / tot, share_gt8h=dur[dur > 8].sum() / tot, ev_le2h=(dur <= 2).mean())
    # daylight share of outage-hours (06-18 local)
    h_out = np.concatenate([hr[s:s + l] for s, l in ev]); r["daylight_share"] = ((h_out >= 6) & (h_out < 18)).mean()
    for B in (1, 2, 4, 8):
        soc = np.minimum(1, up_before / (2 * B)); soc[0] = 1
        r[f"cover_{B}h"] = np.minimum(dur, B * soc).sum() / tot
    mid = ok & (hr >= 10) & (hr < 14); eve = ok & (hr >= 18) & (hr < 22); r["avail_midday"] = a[mid].mean(); r["avail_evening"] = a[eve].mean()
    rows.append(r)
S = pd.DataFrame(rows); S.to_csv(f"docs/results/{tag}_scan1_sites.csv", index=False)
q = lambda c: f"{S[c].median():.3f} (p10 {S[c].quantile(.1):.3f}, p90 {S[c].quantile(.9):.3f})"
print(f"== {tag}: {len(S)} sites")
for c in ["avail", "ev_per_day", "med_h", "p90_h", "share_gt4h", "share_gt8h", "ev_le2h", "daylight_share", "avail_midday", "avail_evening", "cover_1h", "cover_2h", "cover_4h", "cover_8h"]: print(f"  {c:15s} {q(c)}")
print(f"  spread of availability across sites: min {S.avail.min():.2f}, max {S.avail.max():.2f}; sites below 60% availability: {(S.avail < .6).mean():.0%}")
# system-wide vs local
D = (df[S.site] == 0).astype(float).where(df[S.site].notna()); share = D.mean(1); n_obs = df[S.site].notna().sum(1)
big = (share > 0.5) & (n_obs >= 0.5 * len(S))
tot_site_down = D.sum().sum(); in_big = D[big].sum().sum()
print(f"  time with >50% of sites down together: {big.mean():.1%}; share of all site outage-hours inside those system-wide events: {in_big / tot_site_down:.1%}")
# co-outage structure
Cv = D.corr(min_periods=3000).to_numpy().copy(); np.fill_diagonal(Cv, np.nan)
xy = dv.reindex(S.site)[["lat", "lon"]].to_numpy(float); lat, lon = np.radians(xy[:, 0]), np.radians(xy[:, 1])
dist = 6371 * 2 * np.arcsin(np.sqrt(np.sin((lat[:, None] - lat[None]) / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None]) * np.sin((lon[:, None] - lon[None]) / 2) ** 2))
iu = np.triu_indices(len(S), 1); cv = Cv[iu]; dd = dist[iu]; m = ~np.isnan(cv) & ~np.isnan(dd)
print(f"  pairwise outage correlation: median {np.median(cv[m]):.3f}; pairs <5 km {np.nanmedian(cv[m & (dd < 5)]):.3f}, 5-50 km {np.nanmedian(cv[m & (dd >= 5) & (dd < 50)]):.3f}, >50 km {np.nanmedian(cv[m & (dd >= 50)]):.3f}")
hi = m & (cv > 0.4); far = hi & (dd > 50)
print(f"  pairs with correlation > 0.4: {hi.sum()} of {m.sum()}; of those, farther than 50 km apart: {far.sum()}")
best = np.nanmax(Cv, 1); print(f"  each site's best partner correlation: median {np.nanmedian(best):.2f}; share of sites with a partner > 0.5: {np.mean(best > 0.5):.0%}")
