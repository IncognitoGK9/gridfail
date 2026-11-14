"""Hourly weather for a point: Open-Meteo (ERA5 archive / forecast) and NASA POWER. Cached as Parquet."""
from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

import pandas as pd
import requests

OPEN_METEO_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_FORECAST = "https://api.open-meteo.com/v1/forecast"
NASA_POWER = "https://power.larc.nasa.gov/api/temporal/hourly/point"
OM_VARS = ["temperature_2m", "relative_humidity_2m", "precipitation", "wind_speed_10m",
           "wind_gusts_10m", "cloud_cover", "shortwave_radiation"]
POWER_VARS = {"T2M": "temperature_2m", "PRECTOTCORR": "precipitation", "WS10M": "wind_speed_10m",
              "ALLSKY_SFC_SW_DWN": "shortwave_radiation"}
DEFAULT_CACHE = Path(os.environ.get("GRIDFAIL_CACHE", "data/cache/weather"))


def _key(*parts) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:20]


def _year_chunks(start: pd.Timestamp, end: pd.Timestamp):
    s = start
    while s <= end:
        e = min(pd.Timestamp(year=s.year, month=12, day=31), end)
        yield s, e
        s = e + pd.Timedelta(days=1)


def _get(session, url, params, timeout, tries: int = 8):
    """GET with exponential backoff on 429 and 5xx (Open-Meteo rate-limits per minute and per hour)."""
    for i in range(tries):
        try:
            r = session.get(url, params=params, timeout=timeout)
        except (requests.ConnectionError, requests.Timeout):
            if i == tries - 1:
                raise
            time.sleep(min(2 ** i * 5, 90))
            continue
        code = getattr(r, "status_code", 200)
        if code != 429 and not (isinstance(code, int) and code >= 500):
            r.raise_for_status()
            return r
        time.sleep(min(2 ** i * 5, 90))
    r.raise_for_status()
    return r


def _open_meteo_chunk(lat, lon, s, e, session, url):
    params = {"latitude": lat, "longitude": lon, "start_date": s.strftime("%Y-%m-%d"),
              "end_date": e.strftime("%Y-%m-%d"), "hourly": ",".join(OM_VARS), "timezone": "UTC"}
    r = _get(session, url, params, 60)
    h = r.json()["hourly"]
    df = pd.DataFrame({k: h[k] for k in OM_VARS}, index=pd.to_datetime(h["time"], utc=True))
    return df


def _power_chunk(lat, lon, s, e, session):
    params = {"parameters": ",".join(POWER_VARS), "community": "RE", "latitude": lat, "longitude": lon,
              "start": s.strftime("%Y%m%d"), "end": e.strftime("%Y%m%d"), "format": "JSON", "time-standard": "UTC"}
    r = _get(session, NASA_POWER, params, 120)
    par = r.json()["properties"]["parameter"]
    cols = {}
    for p, name in POWER_VARS.items():
        ser = pd.Series(par[p])
        ser.index = pd.to_datetime(ser.index, format="%Y%m%d%H", utc=True)
        cols[name] = ser.where(ser > -900)   # -999 is the POWER fill value
    return pd.DataFrame(cols)


def get_weather(lat: float, lon: float, start, end, source: str = "open-meteo",
                cache_dir: Path | str | None = None, session=None, forecast: bool = False) -> pd.DataFrame:
    """Hourly UTC weather for [start, end] inclusive dates. Chunked by year, cached per request."""
    session = session or requests
    cache = Path(cache_dir) if cache_dir else DEFAULT_CACHE
    cache.mkdir(parents=True, exist_ok=True)
    s, e = pd.Timestamp(start).tz_localize(None), pd.Timestamp(end).tz_localize(None)
    f = cache / f"{source}_{_key(round(lat, 3), round(lon, 3), s.date(), e.date(), forecast)}.parquet"
    if f.exists():
        return pd.read_parquet(f)
    parts = []
    for cs, ce in _year_chunks(s, e):
        fc = cache / f"{source}_chunk_{_key(round(lat, 3), round(lon, 3), cs.date(), ce.date(), forecast)}.parquet"
        if fc.exists():                      # a rate-limited download resumes where it stopped
            parts.append(pd.read_parquet(fc))
            continue
        if source == "open-meteo":
            part = _open_meteo_chunk(lat, lon, cs, ce, session,
                                     OPEN_METEO_FORECAST if forecast else OPEN_METEO_ARCHIVE)
        elif source == "nasa-power":
            part = _power_chunk(lat, lon, cs, ce, session)
        else:
            raise ValueError(f"unknown source {source!r}")
        part.to_parquet(fc)
        parts.append(part)
    df = pd.concat(parts).sort_index()
    df = df[~df.index.duplicated()]
    df.index.name = "time"
    df.to_parquet(f)
    return df


# Fixed scales (no fitting, so nothing leaks from the test block): value / scale, precipitation as log1p(mm).
WX_SCALE = {"temperature_2m": 40.0, "relative_humidity_2m": 100.0, "precipitation": None, "wind_speed_10m": 50.0,
            "wind_gusts_10m": 80.0, "cloud_cover": 100.0, "shortwave_radiation": 1000.0}
WX_DIM = 2 * len(OM_VARS) + 2


def grid_cell(lat: float, lon: float, step: float = 0.25):
    """Snap a coordinate to the reanalysis grid so that neighbouring sites share one download."""
    return round(round(lat / step) * step, 3), round(round(lon / step) * step, 3)


def weather_features(weather: pd.DataFrame, times: pd.DatetimeIndex, ahead_h: int = 6) -> "np.ndarray":
    """Per origin time (UTC): each variable at the origin hour and its mean over the next ``ahead_h`` hours,
    plus precipitation summed over the past 24 h and the maximum gust over the next ``ahead_h`` hours (decision D36).
    The look-ahead columns come from reanalysis, i.e. they stand for a perfect weather forecast."""
    import numpy as np
    w = weather[OM_VARS].sort_index().astype(float)
    w = w[~w.index.duplicated()]
    full = pd.date_range(w.index[0], w.index[-1], freq="h")
    w = w.reindex(full).ffill()
    sc = pd.DataFrame({c: (np.log1p(w[c].clip(lower=0)) if WX_SCALE[c] is None else w[c] / WX_SCALE[c]) for c in OM_VARS})
    fut = sc[::-1].rolling(ahead_h, min_periods=1).mean()[::-1].shift(-1)          # mean over hours t+1..t+ahead
    p24 = np.log1p(w["precipitation"].clip(lower=0).rolling(24, min_periods=1).sum()) / 3.0
    gmax = (w["wind_gusts_10m"][::-1].rolling(ahead_h, min_periods=1).max()[::-1].shift(-1)) / WX_SCALE["wind_gusts_10m"]
    tab = pd.concat([sc, fut.add_suffix("_next"), p24.rename("precip_24h"), gmax.rename("gust_max_next")], axis=1)
    t = pd.DatetimeIndex(times)
    t = t.tz_localize("UTC") if t.tz is None else t.tz_convert("UTC")
    out = tab.reindex(t.floor("h")).to_numpy()
    return np.nan_to_num(out).astype(np.float32)
