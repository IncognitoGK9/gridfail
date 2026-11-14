#!/usr/bin/env python3
"""Train and save gridfail-survival-v0: the pooled network (config C, no weather) on all eligible sites of Uttar Pradesh
and Sierra Leone and a 300-site random subset of Accra, each site up to the start of its test block (train + validation,
so the paper's test numbers apply to this model). Epochs are fixed at 4 (the Accra choice; decision D44).
Usage: PYTHONPATH=src python scripts/export_v0.py [models/gridfail-survival-v0.pt]"""
import json, os, sys, time
sys.path.insert(0, "src"); sys.path.insert(0, "experiments")
import numpy as np, pandas as pd
from e3b import prep
from gridfail.survival.adapt import train_bundle

out = sys.argv[1] if len(sys.argv) > 1 else "models/gridfail-survival-v0.pt"
SRC = [("data/derived/esmi_uttar_pradesh_bins.pkl", "Asia/Kolkata", 4, 0, "uttar_pradesh"),
       ("data/derived/nline_sierra-leone_bins.pkl", "Africa/Freetown", 4, 0, "sierra_leone"),
       ("data/derived/nline_ghana_bins.pkl", "Africa/Accra", 24, 300, "accra")]
t0 = time.time(); series, counts = [], {}
for pkl, tz, stride, cap, tag in SRC:
    df = pd.read_pickle(pkl); sites = []
    for c in df.columns:
        ser = df[c].loc[df[c].first_valid_index():df[c].last_valid_index()]
        p = prep(c, ser)
        if p:
            sites.append((f"{tag}:{c}", p["ser"].iloc[:p["cpos"]], tz, stride))
    del df
    if cap and len(sites) > cap:
        pick = sorted(np.random.default_rng(0).choice(len(sites), cap, replace=False))
        sites = [sites[i] for i in pick]
    counts[tag] = len(sites); series += sites
    print(f"[{time.time()-t0:5.0f}s] {tag}: {len(sites)} sites", flush=True)
b = train_bundle(series, hidden=128, epochs=4, meta_extra=dict(trained_on=counts, date=str(pd.Timestamp.now().date())))
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
b.save(out)
print(f"[{time.time()-t0:5.0f}s] saved {out} ({os.path.getsize(out)/1e6:.1f} MB); {json.dumps(b.meta)}", flush=True)
