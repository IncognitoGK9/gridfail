# gridfail

Code, synthetic fleet generator, saved per-site results and figure scripts for

**Quantile Models of Outage Share at Grid-Monitored Sites: Predictability Ceiling and Matched-Control Cold-Start Evaluation**
Zablon Ombiro, School of Computing and Engineering Sciences, Strathmore University, Nairobi, Kenya (`zablon.ombiro@strathmore.edu`)

## What the paper does

For a site that logs whether the grid is up, the paper predicts the **share of the next 12 or 24 hours the grid will be down**, as quantiles scored by pinball loss against each site's time-of-week average (skill = 1 − loss / climatology loss). It asks three questions on three fleets (Uttar Pradesh, Sierra Leone, Accra):

1. **Ceiling.** How much do recent outages add over the calendar alone, at sites whose outages follow no clock?
2. **Neighbours.** Do other sites in the fleet help a site that already has history?
3. **New sites.** How should a model for a site with days of history be tested? The usual comparison with a naive own-history table overstates the gain on synthetic fleets where neighbours carry no information; a matched shuffled-neighbour control is needed.

Every number in the paper is written by script from the saved result files, and the paper reports the decision rules it missed.

## Layout

| Path | Contents |
|---|---|
| `src/gridfail/` | library: event tables, regularity index, splits, baselines, weather features, survival-model prototype, API |
| `experiments/` | one script per experiment (E-numbers below) and the synthetic generator `synth2_make.py` |
| `scripts/` | data download and bin building |
| `docs/results/` | saved per-site results (CSV and JSON) from every run in the paper |
| `paper4/scripts/` | scripts that turn `docs/results` into tables, numbers and figures |
| `paper4/results/` | summary tables built by those scripts |
| `paper4/tex/`, `paper4/figs/` | paper source, generated numbers and tables, figures |
| `run_*.sh`, `paper4/scripts/run_*.sh` | the shell drivers used to run the experiments |
| `tests/` | unit tests |

| Experiment script | Used for |
|---|---|
| `e14_e15.py` | ceiling: climatology C, calendar model Q0, recency model Q1, entropy limit |
| `e11_spatial.py` | neighbour values at established sites (onset skill) |
| `e21_e25.py` | hidden-schedule model; learned, distance and random neighbour graphs |
| `e29_ser.py` | stress-exposure model and shifted-series control |
| `e30_coldstart.py` | cold-start protocol: OWN, F0, F1, COLD, COLDS, FULL |
| `synth2_make.py` | synthetic fleets with planted effects (null, district rates, daily shapes, stress) |

## Install

Python 3.10 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[experiments,dev]"
pytest -m "not network"
```

## Reproduce the paper

### A. Tables, numbers and figures from the saved results (no raw data, minutes)

`docs/results/` holds the per-site result files the paper is built from. From the repository root:

```bash
cd paper4/scripts
for s in a1_ceiling a2_fleet_old a3_coldstart a4_detection a8_tables; do python $s.py; done
python a6_macros.py && python a7_macros_extra.py     # writes paper4/tex/numbers.tex (a7 appends, run after a6)
for f in f1_detection f2_coldstart f3_trap f4_ceiling; do python $f.py; done
python verify_numbers.py                              # recomputes headline numbers with a different bootstrap seed
cd ../tex && latexmk -pdf paper.tex                   # needs a LaTeX installation
```

All intervals are 95% percentile intervals from a site-level bootstrap (2000 resamples, fixed seeds). `paper4/results/data_table.csv` (fleet sizes and record lengths) is shipped; `a5_data.py` rebuilds it and needs the bin files from step B1. Run from a clean copy, part A reproduces `numbers.tex` exactly and the paper compiles to 9 pages.

### B. Rerun the experiments from the raw data

**B1. Get the data and build half-hourly availability tables** (`data/derived/`).

- nLine GridWatch (Accra, Sierra Leone), CC BY-NC 4.0, <https://nline.io/public-data/gridwatch>. The API key goes in a file `.access_token` at the repository root (it is in `.gitignore`; never commit it).
- ESMI minute-wise voltage (Uttar Pradesh), CC0 on Harvard Dataverse, doi:10.7910/DVN/CLLZZM, <https://watchyourpower.org>. About 2.4 GB.

```bash
python scripts/nline_pull_all.py all                                   # raw GridWatch days, resumable
python scripts/nline_build_bins.py data/raw/nline ghana data/derived
python scripts/nline_build_bins.py data/raw/nline sierra-leone data/derived
python scripts/nline_devices.py data/raw/nline ghana data/derived
python scripts/nline_devices.py data/raw/nline sierra-leone data/derived
python scripts/download_esmi.py                                        # data/raw/esmi
python scripts/esmi_build_state.py "Uttar Pradesh"
python scripts/esmi_sites.py "Uttar Pradesh"
```

A bin is "down" when fewer than five of its minutes are powered (ESMI, powered means 130 V or more) or when at least half its readings carry the unpowered flag (nLine); bins with too few readings are missing and are never filled.

**B2. Run the experiments.** Each script takes `<bins.pkl> <devices.csv> <tag>` and writes `docs/results/<tag>_*_sites.csv` and `_summary.json`. Time zones: `Asia/Kolkata` (UP), `Africa/Freetown` (SL), `Africa/Accra` (Accra). The Accra runs use a 300-site subset.

```bash
export PYTHONPATH=src GRIDFAIL_ONLYUP=1 PYTHONWARNINGS=ignore
UP=data/derived/esmi_uttar_pradesh; SL=data/derived/nline_sierra-leone; AC=data/derived/nline_ghana
# ceiling (E14/E15)
GRIDFAIL_TZ=Asia/Kolkata    python experiments/e14_e15.py ${UP}_bins.pkl ${UP}_devices.csv uttar_pradesh_up
GRIDFAIL_TZ=Africa/Freetown python experiments/e14_e15.py ${SL}_bins.pkl ${SL}_devices.csv sierra_leone_up
GRIDFAIL_TZ=Africa/Accra GRIDFAIL_MAXSITES=300 GRIDFAIL_STRIDE=24 \
                            python experiments/e14_e15.py ${AC}_bins.pkl ${AC}_devices.csv accra_sub_up
# neighbours at established sites (E11, E21/E25, E29): see run_e21.sh, run_e29.sh and run_e11.sh for all three fleets
# cold start (E30), real fleets
GRIDFAIL_TZ=Asia/Kolkata    python experiments/e30_coldstart.py ${UP}_bins.pkl ${UP}_devices.csv e30_up
GRIDFAIL_TZ=Africa/Freetown python experiments/e30_coldstart.py ${SL}_bins.pkl ${SL}_devices.csv e30_sl
```

The `run_*.sh` drivers contain the exact environment variables and tags used for every result file; `docs/results/README.md` maps result files to scripts. Their paths point to the author's machine, so edit the first `cd` line before running them.

**B3. Synthetic fleets with planted effects** (null fleets, planted district rates and daily shapes, stress dose-response, graph positive control). This driver skips results that already exist, so it can be stopped and restarted:

```bash
bash paper4/scripts/run_remaining_laptop.sh
```

A single fleet, for example a null fleet with seed 3, then its cold-start evaluation:

```bash
python experiments/synth2_make.py data/synth/null_s3 --seed 3
python experiments/e30_coldstart.py data/synth/null_s3_bins.pkl data/synth/null_s3_devices.csv sy_null_s3
```

After B2 and B3, run part A again to rebuild tables, numbers and figures.

## Results at a glance

The paper's tables list every number with its interval. Per-site values are in `docs/results/*_sites.csv`; the 9 claims and their verdicts (kept, softened, not claimed, dropped) are in the claims table of the paper.

## Prediction API prototype

`src/gridfail/api` is a small FastAPI service (keys, sites, records, `GET /v1/sites/{id}/predict`). It returns a climatology prediction unless a trained survival model is loaded. It is a prototype and is not part of the paper's results.

```bash
pip install -e ".[api]"
uvicorn gridfail.api.app:create_app --factory --port 8000     # docs at http://localhost:8000/docs
```

## Licence and citation

Code: Apache-2.0 (`LICENSE`). Data keep their own licences (ESMI CC0; nLine GridWatch CC BY-NC 4.0). Cite with `CITATION.cff`.
