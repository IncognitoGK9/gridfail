#!/usr/bin/env python3
"""E0: ESMI CSVs -> 30-minute availability for every location in one state.
Run from the project folder:  python3 scripts/esmi_build_state.py "Uttar Pradesh"
Writes data/derived/esmi_<state>_bins.pkl (columns = sites, index = UTC half-hours, 1 up / 0 down / NaN gap)."""
import os, sys, time
sys.path.insert(0, "src")
from gridfail import esmi

state = sys.argv[1]
os.makedirs("data/derived", exist_ok=True)
out = f"data/derived/esmi_{state.lower().replace(' ', '_')}_bins.pkl"
t = time.time()
esmi.build_state("data/raw/esmi", state, out_path=out, log=lambda m, **k: print(m, f"[{time.time()-t:.0f}s]", flush=True))
print("saved", out, flush=True)
