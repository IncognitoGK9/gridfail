#!/usr/bin/env python3
"""Pull ALL public GridWatch data (Accra = ghana, and sierra-leone) once, resumable, in parallel.
Each day is reduced to one row per device per 30-minute bin: counts of readings, readings with
is_powered false, readings with voltage < 130 V, mean voltage, plus district / site / coordinates.
That is all the model needs and keeps the whole archive to a few GB.

Run from nline-data-api:
  caffeinate -i uv run python ../gridfail/scripts/nline_pull_all.py all
  (or: ghana | sierra-leone ; optional dates: ... all 2022-01-01 2023-01-01)
Output: ~/Development/gridfail-work/gridfail/data/raw/nline/<country>/YYYY-MM-DD.parquet
Re-run the same command after any interruption; finished days are skipped."""
import io, json, os, re, sys, time
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed

import polars as pl
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.fs as fs
import requests

BUCKET = "nline-public-data"
OUT = os.environ.get("NLINE_OUT", os.path.expanduser("~/Development/gridfail-work/gridfail/data/raw/nline"))
WANT = ["time", "respondent_id", "core_id", "site_id", "district", "region", "site_latitude", "site_longitude", "voltage", "is_powered"]


def list_objects(prefix):
    names, token = [], None
    while True:
        params = {"prefix": prefix, "maxResults": 1000}
        if token:
            params["pageToken"] = token
        j = requests.get(f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o", params=params, timeout=60).json()
        names += [i["name"] for i in j.get("items", []) if i["name"].endswith(".parquet")]
        token = j.get("nextPageToken")
        if not token:
            return names


def list_days(country):
    """Day partitions from the bucket's JSON listing (pyarrow's directory listing misses them)."""
    days, token = [], None
    while True:
        params = {"delimiter": "/", "prefix": f"{country}/gridwatch_data/parquet/", "maxResults": 1000}
        if token:
            params["pageToken"] = token
        j = requests.get(f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o", params=params, timeout=60).json()
        for p in j.get("prefixes", []):
            m = re.search(r"day=(\d{4}-\d{2}-\d{2})", p)
            if m:
                days.append(m.group(1))
        token = j.get("nextPageToken")
        if not token:
            return sorted(set(days))


_DS = {}


def get_ds(country):
    """Same access path as the nline client (anonymous GCS, hive partition 'day'); opened once per worker."""
    if country not in _DS:
        part = ds.partitioning(pa.schema([("day", pa.timestamp("s"))]), flavor="hive")
        _DS[country] = ds.dataset(f"{BUCKET}/{country}/gridwatch_data/parquet",
                                  filesystem=fs.GcsFileSystem(anonymous=True), partitioning=part)
    return _DS[country]


def pull_day(args):
    country, day = args
    f = f"{OUT}/{country}/{day}.parquet"
    if os.path.exists(f):
        return day, "skip", 0, 0.0
    t = time.time()
    d = get_ds(country)
    cols = [c for c in WANT if c in d.schema.names]
    flt = ds.field("day") == pa.scalar(datetime.strptime(day, "%Y-%m-%d"), pa.timestamp("s"))
    df = pl.from_arrow(d.to_table(columns=cols, filter=flt))
    idc = "respondent_id" if "respondent_id" in df.columns else "core_id"
    low = (pl.col("voltage") < 130).cast(pl.Int32) if "voltage" in df.columns else pl.lit(None)
    unp = (~pl.col("is_powered")).cast(pl.Int32) if "is_powered" in df.columns else pl.lit(None)
    first = [pl.col(c).first() for c in ("site_id", "district", "region", "site_latitude", "site_longitude") if c in df.columns]
    agg = (df.with_columns(bin=pl.col("time").dt.truncate("30m"))
             .group_by([idc, "bin"]).agg([pl.len().alias("n_obs"), unp.sum().alias("n_unpowered"),
                                           low.sum().alias("n_lowv"), pl.col("voltage").mean().alias("v_mean")] + first)
             .rename({idc: "device"}).sort(["device", "bin"]))
    os.makedirs(f"{OUT}/{country}", exist_ok=True)
    agg.write_parquet(f + ".tmp")
    os.replace(f + ".tmp", f)
    return day, "ok", df.height, time.time() - t


if __name__ == "__main__":
    which = sys.argv[1]
    key = json.load(open(".access_token"))["token"]
    r = requests.post("https://nline.io/api/public-data", json={"action": "validate", "apiKey": key}, timeout=30)
    print(f"key check: HTTP {r.status_code} {r.text[:40]!r}", flush=True)
    if r.status_code != 200 or not r.json().get("valid"):
        sys.exit("API key not valid; stop.")
    countries = ["ghana", "sierra-leone"] if which == "all" else [which]
    lo = sys.argv[2] if len(sys.argv) > 2 else "0000"
    hi = sys.argv[3] if len(sys.argv) > 3 else "9999"
    jobs = []
    for c in countries:
        days = [d for d in list_days(c) if lo <= d < hi]
        print(f"{c}: {len(days)} days ({days[0] if days else '-'} to {days[-1] if days else '-'})", flush=True)
        jobs += [(c, d) for d in days]
    t0, done, rows = time.time(), 0, 0
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 2)) as ex:
        for fu in as_completed([ex.submit(pull_day, j) for j in jobs]):
            try:
                day, st, n, secs = fu.result()
            except Exception as e:
                print("FAILED a day (re-run to retry):", repr(e)[:200], flush=True)
                continue
            done += 1
            rows += n
            if st == "ok" and (done <= 4 or done % 20 == 0):
                print(f"{done}/{len(jobs)} {day}: {n:,} rows in {secs:.0f}s  [{(time.time()-t0)/60:.1f} min elapsed]", flush=True)
    print(f"done: {done}/{len(jobs)} days, {rows:,} raw rows reduced", flush=True)
