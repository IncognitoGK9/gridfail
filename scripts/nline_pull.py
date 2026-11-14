#!/usr/bin/env python3
"""Pull GridWatch Accra one day at a time to data/raw/nline/YYYY-MM-DD.parquet (needed columns only).
Run from nline-data-api:
  uv run python ../gridfail/scripts/nline_pull.py 2022-01-01 2022-01-03            (end date exclusive)
  uv run python ../gridfail/scripts/nline_pull.py 2022-01-01 2023-01-01 "Achimota,Dansoman,Kaneshie"   (districts)
  uv run python ../gridfail/scripts/nline_pull.py --districts 2023-01-01             (list district names for that day)
Whole days only: the client returns nothing for a window inside one day. Skips days already saved."""
import json, os, sys, time
from datetime import datetime, timedelta

import polars as pl
import requests
from nline_data_api import fetch_data

COLS = ["time", "respondent_id", "site_id", "district", "site_latitude", "site_longitude", "voltage", "is_powered"]
key = json.load(open(".access_token"))["token"]
r = requests.post("https://nline.io/api/public-data", json={"action": "validate", "apiKey": key}, timeout=30)
print(f"key check: HTTP {r.status_code} {r.text[:60]!r}", flush=True)

if sys.argv[1] == "--districts":
    d = datetime.strptime(sys.argv[2], "%Y-%m-%d")
    df = fetch_data(f"{d:%Y-%m-%d} 00:00", f"{d + timedelta(days=1):%Y-%m-%d} 00:00")
    print(df.group_by("district").agg(pl.col("respondent_id").n_unique().alias("devices")).sort("devices", descending=True))
    sys.exit()

out = os.path.expanduser("~/Development/gridfail-work/gridfail/data/raw/nline")
os.makedirs(out, exist_ok=True)
d, end = (datetime.strptime(x, "%Y-%m-%d") for x in sys.argv[1:3])
districts = [x.strip() for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else None
while d < end:
    f = f"{out}/{d:%Y-%m-%d}.parquet"
    if os.path.exists(f):
        print("skip", f, flush=True)
    else:
        t = time.time()
        df = fetch_data(f"{d:%Y-%m-%d} 00:00", f"{d + timedelta(days=1):%Y-%m-%d} 00:00",
                        {"district": districts} if districts else None)
        df.select([c for c in COLS if c in df.columns]).write_parquet(f)
        print(f"{d:%Y-%m-%d}: {df.shape} in {time.time()-t:.0f}s", flush=True)
    d += timedelta(days=1)
print("done", flush=True)
