from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from gridfail.api.app import create_app
from gridfail.synthetic import synthetic_availability


@pytest.fixture
def client(tmp_path):
    return TestClient(create_app(str(tmp_path / "t.sqlite")))


def key(client, email="a@b.org"):
    return {"X-API-Key": client.post("/v1/keys", json={"email": email}).json()["api_key"]}


def test_auth_required(client):
    assert client.get("/v1/sites").status_code == 401
    assert client.get("/v1/sites", headers={"X-API-Key": "nope"}).status_code == 401


def test_key_rate_limit_and_bad_email(client):
    assert client.post("/v1/keys", json={"email": "bad"}).status_code == 422
    for _ in range(5):
        assert client.post("/v1/keys", json={"email": "x@y.org"}).status_code == 201
    assert client.post("/v1/keys", json={"email": "x@y.org"}).status_code == 429


def test_site_lifecycle_and_isolation(client):
    h1, h2 = key(client, "1@a.org"), key(client, "2@a.org")
    r = client.post("/v1/sites", json={"name": "Kampala 1", "lat": 0.3, "lon": 32.6, "timezone": "Africa/Kampala"}, headers=h1)
    sid = r.json()["id"]
    assert len(client.get("/v1/sites", headers=h1).json()) == 1
    assert client.get("/v1/sites", headers=h2).json() == []
    assert client.get(f"/v1/sites/{sid}/records", headers=h2).status_code == 404
    assert client.post("/v1/sites", json={"name": "x", "lat": 0, "lon": 0, "timezone": "Mars/Base"}, headers=h1).status_code == 422
    assert client.delete(f"/v1/sites/{sid}", headers=h1).status_code == 204
    assert client.get("/v1/sites", headers=h1).json() == []


def _load(client, h, sid, days, seed=1):
    s = synthetic_availability(days=days, seed=seed)
    recs = [{"timestamp": t.isoformat(), "state": "up" if v == 1 else "down"} for t, v in s.items()]
    assert client.post(f"/v1/sites/{sid}/records", json={"records": recs}, headers=h).status_code == 201
    return s


def test_predict_climatology(client):
    h = key(client)
    sid = client.post("/v1/sites", json={"name": "s", "lat": 0, "lon": 0}, headers=h).json()["id"]
    assert client.get(f"/v1/sites/{sid}/predict", headers=h).status_code == 409
    _load(client, h, sid, 40)
    p = client.get(f"/v1/sites/{sid}/predict", headers=h).json()
    assert p["model"] == "climatology-v0" and p["confidence"] == "adapted-30d" and p["history_days"] >= 39
    assert len(p["p_up"]) == 48 and all(0 <= x["p_up"] <= 1 for x in p["p_up"])
    if p["state_at_origin"] == "up":
        assert 0 <= p["p_outage_within"]["1h"] <= p["p_outage_within"]["6h"] <= 1
    recs = client.get(f"/v1/sites/{sid}/records?limit=5", headers=h).json()
    assert recs["count"] == 5


def test_confidence_tiers(client):
    h = key(client)
    sid = client.post("/v1/sites", json={"name": "s", "lat": 0, "lon": 0}, headers=h).json()["id"]
    _load(client, h, sid, 3)
    assert client.get(f"/v1/sites/{sid}/predict", headers=h).json()["confidence"] == "zero-shot"


def test_record_validation(client):
    h = key(client)
    sid = client.post("/v1/sites", json={"name": "s", "lat": 0, "lon": 0}, headers=h).json()["id"]
    bad = {"records": [{"timestamp": "2024-01-01T00:00:00Z", "state": "maybe"}]}
    assert client.post(f"/v1/sites/{sid}/records", json=bad, headers=h).status_code == 422


@pytest.fixture
def model_client(tmp_path):
    torch = pytest.importorskip("torch")
    from gridfail.survival.adapt import train_bundle
    series = [(f"s{i}", synthetic_availability(days=60, seed=i), "UTC") for i in range(3)]
    path = str(tmp_path / "m.pt")
    train_bundle(series, hidden=16, epochs=1, stride=8, log=lambda *_: None).save(path)
    return TestClient(create_app(str(tmp_path / "t.sqlite"), model_path=path))


def test_survival_predict_and_evaluate(model_client):
    client = model_client
    assert client.get("/v1/health").json()["model"] == "gridfail-survival-v0"
    h = key(client)
    sid = client.post("/v1/sites", json={"name": "s", "lat": 0, "lon": 0}, headers=h).json()["id"]
    assert client.get(f"/v1/sites/{sid}/evaluate", headers=h).status_code == 409        # no records
    _load(client, h, sid, 5, seed=7)
    p = client.get(f"/v1/sites/{sid}/predict", headers=h).json()
    assert p["model"] == "gridfail-survival-v0" and p["confidence"] == "zero-shot"
    assert len(p["p_up"]) == 48 and all(0 <= x["p_up"] <= 1 for x in p["p_up"])
    assert client.get(f"/v1/sites/{sid}/evaluate", headers=h).status_code == 409        # fewer than 14 days
    client.delete(f"/v1/sites/{sid}", headers=h)
    sid = client.post("/v1/sites", json={"name": "s2", "lat": 0, "lon": 0}, headers=h).json()["id"]
    _load(client, h, sid, 45, seed=8)
    p = client.get(f"/v1/sites/{sid}/predict", headers=h).json()
    assert p["confidence"] == "adapted-30d" and len(p["p_up"]) == 48
    if p["state_at_origin"] == "up":
        w = p["p_outage_within"]
        assert 0 <= w["1h"] <= w["6h"] <= w["24h"] <= 1 and len(p["onset_cdf"]) == 48
    else:
        assert len(p["remaining_duration_cdf"]) == 48
    e = client.get(f"/v1/sites/{sid}/evaluate", headers=h).json()
    assert e["status"] in ("ok", "insufficient") and e["held_out_days"] == 7
    if e["status"] == "ok":
        assert -5 < e["onset_bss_6h_vs_climatology"] <= 1
