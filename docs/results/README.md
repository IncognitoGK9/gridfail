# Results map
Every CSV and figure in `results/` must have one row here: file, script, commit, date generated. Nothing is hand-edited.

| File | Script | Commit | Date |
|---|---|---|---|
| uttar_pradesh_sites.csv | experiments/e1_e3.py | uncommitted | 2026-11-09 |
| uttar_pradesh_summary.json | experiments/e1_e3.py | uncommitted | 2026-11-09 |
| uttar_pradesh_m2_sites.csv | experiments/e3b.py | uncommitted | 2026-11-09 |
| uttar_pradesh_m2_summary.json | experiments/e3b.py | uncommitted | 2026-11-09 |
| accra_m2_sites.csv, accra_m2_summary.json (superseded by accra_full_m2_*, not cited) | experiments/e3b.py (GRIDFAIL_MAXSITES=150) | uncommitted | 2026-11-10 |
| sierra_leone_m2_sites.csv, sierra_leone_m2_summary.json | experiments/e3b.py | uncommitted | 2026-11-10 |
| accra_full_m2_sites.csv, accra_full_m2_summary.json | experiments/e3b.py (all eligible sites; GRIDFAIL_STRIDE=24, GRIDFAIL_TEST_STRIDE=4; run on the Mac, log in accra_full.log) | uncommitted | 2026-11-10 |
| sierra_leone_e5_sites.csv, sierra_leone_e5_summary.json | experiments/e5_weather.py (stride 4, test stride 1; run in the cloud workspace) | uncommitted | 2026-11-10 |
| sierra_leone_e4_sites.csv, sierra_leone_e4_summary.json (code check, 9 held-out sites; not a result) | experiments/e4_spatial.py | uncommitted | 2026-11-10 |
| accra_sub_e5_sites.csv, accra_sub_e5_summary.json | experiments/e5_weather.py (GRIDFAIL_MAXSITES=300, stride 24, test stride 4; Mac, accra_sub_e5.log) | uncommitted | 2026-11-10 |
| uttar_pradesh_e5_sites.csv, uttar_pradesh_e5_summary.json | experiments/e5_weather.py (stride 4, test stride 1; Mac, up_e5.log) | uncommitted | 2026-11-10 |
| accra_full_e4_sites.csv, accra_full_e4_summary.json | experiments/e4_spatial.py (stride 24, test stride 4; Mac, accra_full_e4.log) | uncommitted | 2026-11-10 |
| uttar_pradesh_e4_sites.csv, uttar_pradesh_e4_summary.json | experiments/e4_spatial.py (stride 4, test stride 4; Mac, up_e4.log) | uncommitted | 2026-11-10 |
| paper/figs/f2.pdf, f3.pdf, f4.pdf, f5.pdf; f2_profiles_<source>.csv | scripts/f2_profiles.py (profiles, needs the bins) and scripts/make_figures.py (figures from the per-site CSVs) | uncommitted | 2026-11-10 |
| <tag>_e6_sites.csv, <tag>_e6_summary.json, <tag>_e10_reliability.csv, <tag>_e10_horizon.csv (B2, B3, optional B4, calibration) | experiments/e6_e10.py (GRIDFAIL_TEST_STRIDE=4 so that E9 can use its hazards) | pending run | |
| <tag>_e9_sites.csv, <tag>_e9_summary.json (dispatch regret) | experiments/e9_dispatch.py (needs data/derived/<tag>_m2_test_hazards.npz from e6_e10.py) | pending run | |
| models/gridfail-survival-v0.pt | scripts/export_v0.py | pending run | |
