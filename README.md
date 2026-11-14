# gridfail

Code, synthetic fleet generator, tests and result tables for the paper *Quantile Models of Outage Share at Grid-Monitored Sites: Predictability Ceiling and Matched-Control Cold-Start Evaluation* (Zablon Ombiro; arXiv version in preparation, not yet published).

The code predicts, for one site, the share of the next 12 or 24 hours the grid will be down, from that site's own power record and, for new sites, from neighbouring sites. It also contains a survival-model prototype for outage onset and duration and an API skeleton. The API returns a climatology prediction (`climatology-v0`) until a trained model is loaded.

## Install
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[model,api,dev]"
pytest -m "not network"                                # 27 tests
```

## Run the API
```bash
uvicorn gridfail.api.app:create_app --factory --port 8000     # docs at http://localhost:8000/docs
```
```bash
KEY=$(curl -s -X POST localhost:8000/v1/keys -H 'content-type: application/json' -d '{"email":"you@org.com"}' | python -c "import sys,json;print(json.load(sys.stdin)['api_key'])")
SITE=$(curl -s -X POST localhost:8000/v1/sites -H "X-API-Key: $KEY" -H 'content-type: application/json' \
  -d '{"name":"Kampala 1","lat":0.31,"lon":32.58,"timezone":"Africa/Kampala"}' | python -c "import sys,json;print(json.load(sys.stdin)['id'])")
curl -X POST localhost:8000/v1/sites/$SITE/records -H "X-API-Key: $KEY" -H 'content-type: application/json' \
  -d '{"records":[{"timestamp":"2026-11-01T06:00:00Z","state":"up"},{"timestamp":"2026-11-01T06:30:00Z","state":"down"}]}'
curl localhost:8000/v1/sites/$SITE/predict -H "X-API-Key: $KEY"
```
Endpoints: `POST /v1/keys`, `POST|GET /v1/sites`, `DELETE /v1/sites/{id}`, `POST|GET /v1/sites/{id}/records`, `GET /v1/sites/{id}/predict`, `GET /v1/health`.

## Use the library
```python
from gridfail.synthetic import synthetic_availability
from gridfail.baselines import Climatology
from gridfail.survival.data import build_samples
from gridfail.survival.model import HazardNet, fit
s = synthetic_availability(days=150)
m = HazardNet(L=96); fit(m, build_samples(s, L=96), epochs=5)
```

## Weather features
`gridfail.features.weather.get_weather(lat, lon, "2024-01-01", "2024-12-31", source="open-meteo"|"nasa-power")` returns hourly UTC data, cached in `data/cache/weather` as Parquet.

## Data
Keys: nLine key goes in `.access_token` at the repo root (git-ignored). ESMI: `python3 scripts/download_esmi.py --only location`, then without `--only` (about 2.4 GB, keep it outside any Google Drive folder). ESMI is CC0 (Prayas). Licences per source: `docs/decision-log.md`, `CITATION.cff`.

## Decisions and logs
`docs/decision-log.md`, `docs/deviations.md`, `docs/claims-register.md`, `docs/refs.bib`, `docs/testers.md`.
