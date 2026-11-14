"""gridfail public API v1. SQLite storage, hashed API keys. Predictions come from gridfail-survival-v0 when its weights are
present (GRIDFAIL_MODEL, default models/gridfail-survival-v0.pt) and from time-of-day climatology otherwise."""
from __future__ import annotations

import hashlib
import logging
import os
import secrets
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from .. import BIN_MINUTES, __version__
from ..baselines import Climatology
from ..events import state_to_bins

SCHEMA = """
CREATE TABLE IF NOT EXISTS keys(hash TEXT PRIMARY KEY, email TEXT, created TEXT);
CREATE TABLE IF NOT EXISTS sites(id TEXT PRIMARY KEY, key_hash TEXT, name TEXT, lat REAL, lon REAL, tz TEXT, created TEXT);
CREATE TABLE IF NOT EXISTS records(site_id TEXT, ts TEXT, up INTEGER);
CREATE INDEX IF NOT EXISTS rec_site_ts ON records(site_id, ts);
"""
KEYS_PER_EMAIL_PER_DAY = 5


class KeyRequest(BaseModel):
    email: str = Field(pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class SiteIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    timezone: str = "UTC"


class Record(BaseModel):
    timestamp: datetime
    state: str = Field(pattern="^(up|down)$")


class RecordsIn(BaseModel):
    records: list[Record] = Field(min_length=1, max_length=50000)


def _hash(k: str) -> str:
    return hashlib.sha256(k.encode()).hexdigest()


def _utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _cdf(h):
    return 1.0 - np.cumprod(1.0 - np.clip(np.asarray(h, float), 0, 1))


def survival_prediction(pr: dict, step: pd.Timedelta, origin: pd.Timestamp) -> dict:
    """Turn the model's hazards at the origin into the response fields.
    Up: P(up at k) = no failure by k + failed at j and restored within k - j (a second failure after a restoration is ignored).
    Down: P(up at k) = P(restored by k) from the duration head."""
    K = 48
    if pr["state"] == "up":
        h = pr["onset"]
        S = np.cumprod(1 - h)
        f = h * np.concatenate([[1.0], S[:-1]])
        r = np.clip(pr["restore_prior"][1:K + 1], 0, 1)
        R = 1 - np.cumprod(1 - r)
        p_up = np.array([S[k] + sum(f[j] * (R[k - j - 1] if k - j - 1 >= 0 else 0.0) for j in range(k + 1)) for k in range(K)])
        within = {f"{x}h": float(1 - S[2 * x - 1]) for x in (1, 3, 6, 12, 24)}
        extra = dict(p_outage_within=within, onset_cdf=[float(1 - v) for v in S])
    else:
        C = _cdf(pr["duration"])
        p_up = C
        extra = dict(p_outage_within=None, remaining_duration_cdf=[float(v) for v in C], hours_down_so_far=pr["age"] * 0.5)
    return dict(p_up=[{"start": (origin + step * (i + 1)).isoformat(), "p_up": float(min(max(p, 0), 1))} for i, p in enumerate(p_up)], **extra)


def create_app(db_path: str = "gridfail.sqlite", now=lambda: datetime.now(timezone.utc), model_path: str | None = None) -> FastAPI:
    app = FastAPI(title="gridfail", version=__version__,
                  description="Site-level prediction of grid failure onset and duration from a site's own records.")

    def db():
        con = sqlite3.connect(db_path)
        con.row_factory = sqlite3.Row
        try:
            yield con
            con.commit()
        finally:
            con.close()

    with sqlite3.connect(db_path) as con:
        con.executescript(SCHEMA)

    bundle = None
    mp = model_path or os.environ.get("GRIDFAIL_MODEL", "models/gridfail-survival-v0.pt")
    if mp and os.path.exists(mp):
        try:
            from ..survival.adapt import Bundle
            bundle = Bundle.load(mp)
        except Exception as e:                  # keep serving climatology rather than fail to start
            logging.getLogger("gridfail").warning("model not loaded (%s): %s", mp, e)

    def auth(x_api_key: str = Header(default=None), con: sqlite3.Connection = Depends(db)) -> str:
        if not x_api_key or not con.execute("SELECT 1 FROM keys WHERE hash=?", (_hash(x_api_key),)).fetchone():
            raise HTTPException(401, "Missing or invalid X-API-Key. Get one with POST /v1/keys.")
        return _hash(x_api_key)

    def own_site(site_id: str, kh: str, con) -> sqlite3.Row:
        s = con.execute("SELECT * FROM sites WHERE id=? AND key_hash=?", (site_id, kh)).fetchone()
        if not s:
            raise HTTPException(404, "Site not found.")
        return s

    @app.get("/v1/health")
    def health():
        return {"status": "ok", "version": __version__, "model": "gridfail-survival-v0" if bundle else "climatology-v0"}

    @app.post("/v1/keys", status_code=201)
    def make_key(body: KeyRequest, con=Depends(db)):
        since = (now() - timedelta(days=1)).isoformat()
        n = con.execute("SELECT COUNT(*) FROM keys WHERE email=? AND created>?", (body.email.lower(), since)).fetchone()[0]
        if n >= KEYS_PER_EMAIL_PER_DAY:
            raise HTTPException(429, "Too many keys requested for this email today.")
        key = "gf_" + secrets.token_urlsafe(24)
        con.execute("INSERT INTO keys VALUES(?,?,?)", (_hash(key), body.email.lower(), now().isoformat()))
        return {"api_key": key, "note": "Store this key now; only its hash is kept."}

    @app.post("/v1/sites", status_code=201)
    def add_site(body: SiteIn, kh=Depends(auth), con=Depends(db)):
        try:
            ZoneInfo(body.timezone)
        except Exception:
            raise HTTPException(422, f"Unknown timezone {body.timezone!r}.")
        sid = "s_" + uuid.uuid4().hex[:12]
        con.execute("INSERT INTO sites VALUES(?,?,?,?,?,?,?)",
                    (sid, kh, body.name, body.lat, body.lon, body.timezone, now().isoformat()))
        return {"id": sid, **body.model_dump()}

    @app.get("/v1/sites")
    def list_sites(kh=Depends(auth), con=Depends(db)):
        rows = con.execute("SELECT id,name,lat,lon,tz AS timezone FROM sites WHERE key_hash=?", (kh,)).fetchall()
        return [dict(r) for r in rows]

    @app.delete("/v1/sites/{site_id}", status_code=204)
    def delete_site(site_id: str, kh=Depends(auth), con=Depends(db)):
        own_site(site_id, kh, con)
        con.execute("DELETE FROM records WHERE site_id=?", (site_id,))
        con.execute("DELETE FROM sites WHERE id=?", (site_id,))

    @app.post("/v1/sites/{site_id}/records", status_code=201)
    def add_records(site_id: str, body: RecordsIn, kh=Depends(auth), con=Depends(db)):
        own_site(site_id, kh, con)
        con.executemany("INSERT INTO records VALUES(?,?,?)",
                        [(site_id, _utc(r.timestamp).isoformat(), int(r.state == "up")) for r in body.records])
        return {"added": len(body.records)}

    @app.get("/v1/sites/{site_id}/records")
    def get_records(site_id: str, limit: int = 1000, kh=Depends(auth), con=Depends(db)):
        own_site(site_id, kh, con)
        rows = con.execute("SELECT ts, up FROM records WHERE site_id=? ORDER BY ts DESC LIMIT ?",
                           (site_id, min(limit, 10000))).fetchall()
        return {"count": len(rows), "records": [{"timestamp": r["ts"], "state": "up" if r["up"] else "down"}
                                                for r in reversed(rows)]}

    @app.get("/v1/sites/{site_id}/predict")
    def predict(site_id: str, kh=Depends(auth), con=Depends(db)):
        site = own_site(site_id, kh, con)
        rows = con.execute("SELECT ts, up FROM records WHERE site_id=? ORDER BY ts", (site_id,)).fetchall()
        if not rows:
            raise HTTPException(409, "No records for this site yet. POST some to /v1/sites/{id}/records.")
        ts = pd.DatetimeIndex(pd.to_datetime([r["ts"] for r in rows], utc=True))
        avail = state_to_bins(ts, np.array([r["up"] for r in rows]))
        known = avail.dropna()
        history_days = round(len(known) / 48, 1)
        last_state_up = bool(known.iloc[-1] == 1)
        origin = known.index[-1]
        step = pd.Timedelta(minutes=BIN_MINUTES)
        if bundle is not None and len(known) >= 48:
            pr = bundle.predict(avail.loc[:origin], site["tz"])
            return {
                "site_id": site_id, "model": bundle.meta.get("version", "gridfail-survival-v0"), "confidence": pr["confidence"],
                "history_days": pr["history_days"], "origin": origin.isoformat(), "state_at_origin": pr["state"],
                **survival_prediction(pr, step, origin),
                "provenance": "model trained on real records (Uttar Pradesh, Accra, Sierra Leone); this prediction is model output",
                "assumptions": ["Second failures after a restoration are ignored in p_up.",
                                "Skill over time-of-day climatology is small outside regular supply regimes: see /evaluate for your site.",
                                "About 30 days of records are needed before the site adaptation is complete."],
            }
        clim = Climatology(tz=site["tz"]).fit(avail)
        p_up = clim.p_up_path(origin, last_state_up)
        h = clim.onset_hazards(origin)
        within = {f"{k}h": float(1 - np.prod(1 - h[: 2 * k])) for k in (1, 3, 6)} if last_state_up else None
        conf = "zero-shot" if history_days < 7 else "adapted-7d" if history_days < 30 else "adapted-30d"
        step = pd.Timedelta(minutes=BIN_MINUTES)
        return {
            "site_id": site_id, "model": "climatology-v0", "confidence": conf,
            "history_days": history_days, "origin": origin.isoformat(),
            "state_at_origin": "up" if last_state_up else "down",
            "p_outage_within": within,
            "p_up": [{"start": (origin + step * (i + 1)).isoformat(), "p_up": float(p)} for i, p in enumerate(p_up)],
        }

    @app.get("/v1/sites/{site_id}/evaluate")
    def evaluate(site_id: str, kh=Depends(auth), con=Depends(db)):
        site = own_site(site_id, kh, con)
        if bundle is None:
            raise HTTPException(409, "The survival model is not loaded on this server; /evaluate needs it.")
        rows = con.execute("SELECT ts, up FROM records WHERE site_id=? ORDER BY ts", (site_id,)).fetchall()
        if not rows:
            raise HTTPException(409, "No records for this site yet.")
        ts = pd.DatetimeIndex(pd.to_datetime([r["ts"] for r in rows], utc=True))
        avail = state_to_bins(ts, np.array([r["up"] for r in rows]))
        known = avail.dropna()
        if len(known) / 48 < 14:
            raise HTTPException(409, f"Need at least 14 days of records; have {len(known) / 48:.1f}.")
        res = bundle.evaluate(avail.loc[:known.index[-1]], site["tz"])
        return {"site_id": site_id, "model": bundle.meta.get("version", "gridfail-survival-v0"), **res}

    return app
