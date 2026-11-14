"""Thin Python client for the gridfail API. Three steps: register, upload, predict (or evaluate).

    from gridfail.client import Client
    c = Client("https://<space>.hf.space")
    c.register("you@example.org")                      # stores the key on the object; keep it
    site = c.add_site("Clinic A", lat=0.35, lon=32.6, timezone="Africa/Kampala")
    c.upload(site, df)                                 # df: columns timestamp, state ('up'/'down') or up (0/1)
    print(c.predict(site)["p_outage_within"])
"""
from __future__ import annotations

import requests


class Client:
    def __init__(self, base_url: str, api_key: str | None = None, timeout: float = 120):
        self.base, self.key, self.timeout = base_url.rstrip("/"), api_key, timeout

    def _call(self, method, path, **kw):
        r = requests.request(method, self.base + path, headers={"X-API-Key": self.key} if self.key else {},
                             timeout=self.timeout, **kw)
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail", r.text)
            except Exception:
                detail = r.text
            raise RuntimeError(f"{r.status_code} {path}: {detail}")
        return r.json() if r.content else None

    def health(self):
        return self._call("GET", "/v1/health")

    def register(self, email: str) -> str:
        self.key = self._call("POST", "/v1/keys", json={"email": email})["api_key"]
        return self.key

    def add_site(self, name: str, lat: float, lon: float, timezone: str = "UTC") -> str:
        return self._call("POST", "/v1/sites", json=dict(name=name, lat=lat, lon=lon, timezone=timezone))["id"]

    def upload(self, site_id: str, df, chunk: int = 20000) -> int:
        """df with a 'timestamp' column and either 'state' ('up'/'down') or 'up' (1/0, True/False)."""
        import pandas as pd
        d = df.copy()
        d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True).map(lambda t: t.isoformat())
        if "state" not in d:
            d["state"] = d["up"].map(lambda v: "up" if int(v) else "down")
        recs = d[["timestamp", "state"]].to_dict("records")
        n = 0
        for i in range(0, len(recs), chunk):
            n += self._call("POST", f"/v1/sites/{site_id}/records", json={"records": recs[i:i + chunk]})["added"]
        return n

    def predict(self, site_id: str) -> dict:
        return self._call("GET", f"/v1/sites/{site_id}/predict")

    def evaluate(self, site_id: str) -> dict:
        return self._call("GET", f"/v1/sites/{site_id}/evaluate")
