#!/usr/bin/env python3
"""Site table for one ESMI state: district from the location file, coordinates = district centroid from the
Open-Meteo geocoding service (the ESMI location file has no coordinates; decision D36).
Usage: python scripts/esmi_sites.py "Uttar Pradesh"
Writes data/derived/esmi_<state>_devices.csv (index = site, columns lat, lon, district, region)."""
import json, os, sys, time
sys.path.insert(0, "src")
import pandas as pd, requests
from gridfail import esmi

state = sys.argv[1]
loc = esmi.read_locations("data/raw/esmi/ESMI location information.csv")
sub = loc[loc["State"] == state].set_index("site")
sub["District"] = sub["District"].astype(str).str.strip()
# District seats the geocoder does not resolve inside the state (checked by hand, 10 Nov 2026)
OVERRIDES = {"Barabanki|Uttar Pradesh": [26.93, 81.19, "Barabanki (manual)", "Uttar Pradesh"],
             "Gautam Buddh Nagar|Uttar Pradesh": [28.54, 77.39, "Noida (manual)", "Uttar Pradesh"]}
cache_f = "data/cache/geocode.json"
os.makedirs("data/cache", exist_ok=True)
cache = json.load(open(cache_f)) if os.path.exists(cache_f) else {}
out = {}
for d in sorted(sub["District"].dropna().unique()):
    key = f"{d}|{state}"
    if key in OVERRIDES:
        cache[key] = OVERRIDES[key]
    if key not in cache:
        hit = None
        for name in (d, d.replace(" Nagar", ""), d.split()[0]):
            r = requests.get("https://geocoding-api.open-meteo.com/v1/search",
                             params={"name": name, "count": 10, "countryCode": "IN", "format": "json"}, timeout=30)
            res = r.json().get("results") or []
            same = [x for x in res if x.get("admin1") == state]
            if same:                          # only accept a match inside the state
                hit = same[0]
                break
            time.sleep(0.3)
        cache[key] = None if hit is None else [hit["latitude"], hit["longitude"], hit.get("name"), hit.get("admin1")]
        json.dump(cache, open(cache_f, "w"))
        time.sleep(0.2)
    out[d] = cache[key]
    print(f"{d}: {cache[key]}", flush=True)
ok = [v for v in out.values() if v]
clat, clon = (sum(v[0] for v in ok) / len(ok), sum(v[1] for v in ok) / len(ok)) if ok else (float("nan"), float("nan"))
rows = {s: dict(lat=(out[d][0] if out.get(d) else clat), lon=(out[d][1] if out.get(d) else clon), district=d, region=state)
        for s, d in sub["District"].items()}
info = pd.DataFrame(rows).T
f = f"data/derived/esmi_{state.lower().replace(' ', '_')}_devices.csv"
info.to_csv(f)
print(f"saved {f}: {len(info)} sites, {info.district.nunique()} districts, {sum(v is None for v in out.values())} districts not found (state mean used)")
