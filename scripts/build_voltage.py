#!/usr/bin/env python3
"""Usage: python scripts/build_voltage.py esmi "Uttar Pradesh" <bins.pkl> <out.pkl>
       python scripts/build_voltage.py nline sierra-leone|ghana <bins.pkl> <out.pkl>
Writes a DataFrame with the same index and columns as <bins.pkl>: 30-minute mean voltage (NaN where unobserved)."""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import pandas as pd
from gridfail import voltage
kind, arg, bins, out = sys.argv[1:5]
t = time.time()
b = pd.read_pickle(bins)
if kind == "esmi":
    V = voltage.esmi_voltage("data/raw/esmi", arg, b.index, b.columns, log=lambda m: print(f"[{time.time()-t:4.0f}s] {m}", flush=True))
else:
    V = voltage.nline_voltage("data/raw/nline", arg, b.index, b.columns)
V.astype("float32").to_pickle(out)
print(f"[{time.time()-t:4.0f}s] saved {out} {V.shape}; voltage observed in {V.notna().mean().mean():.2f} of bins; median {V.stack().median():.0f} V", flush=True)
