#!/bin/bash
# Overnight chain (handover 4, steps 4-7, 9, 10). Run once: bash run_overnight.sh
# Each step logs to its own file; a failed step does not stop the next one. Do NOT rerun after the backups exist.
cd /Users/incognito/Development/gridfail-work/gridfail || exit 1
source .venv/bin/activate
uv pip install -q lightgbm scikit-learn matplotlib
export PYTHONPATH=src
mkdir -p docs/results
for f in sierra_leone uttar_pradesh; do
  [ -f docs/results/${f}_m2_sites_pre_d34.csv ] || cp docs/results/${f}_m2_sites.csv docs/results/${f}_m2_sites_pre_d34.csv
  [ -f docs/results/${f}_m2_summary_pre_d34.json ] || cp docs/results/${f}_m2_summary.json docs/results/${f}_m2_summary_pre_d34.json
done
UP="data/derived/esmi_uttar_pradesh_bins.pkl data/derived/esmi_uttar_pradesh_devices.csv"
SL="data/derived/nline_sierra-leone_bins.pkl data/derived/nline_sierra-leone_devices.csv"
AC="data/derived/nline_ghana_bins.pkl data/derived/nline_ghana_devices.csv"
echo "== $(date +%H:%M) Sierra Leone M2 rerun"
GRIDFAIL_TZ=Africa/Freetown GRIDFAIL_STRIDE=4 GRIDFAIL_TEST_STRIDE=1 python -u experiments/e3b.py data/derived/nline_sierra-leone_bins.pkl sierra_leone 2>&1 | tee sl_m2.log
echo "== $(date +%H:%M) Uttar Pradesh M2 rerun"
GRIDFAIL_TZ=Asia/Kolkata GRIDFAIL_STRIDE=4 GRIDFAIL_TEST_STRIDE=1 python -u experiments/e3b.py data/derived/esmi_uttar_pradesh_bins.pkl uttar_pradesh 2>&1 | tee up_m2.log
echo "== $(date +%H:%M) E6/E10 Uttar Pradesh"
GRIDFAIL_TZ=Asia/Kolkata GRIDFAIL_STRIDE=4 GRIDFAIL_TEST_STRIDE=4 python -u experiments/e6_e10.py $UP uttar_pradesh 2>&1 | tee up_e6.log
echo "== $(date +%H:%M) E6/E10 Sierra Leone"
GRIDFAIL_TZ=Africa/Freetown GRIDFAIL_STRIDE=4 GRIDFAIL_TEST_STRIDE=4 python -u experiments/e6_e10.py $SL sierra_leone 2>&1 | tee sl_e6.log
echo "== $(date +%H:%M) E9 Uttar Pradesh"
GRIDFAIL_TZ=Asia/Kolkata python -u experiments/e9_dispatch.py $UP uttar_pradesh 2>&1 | tee up_e9.log
echo "== $(date +%H:%M) E9 Sierra Leone"
GRIDFAIL_TZ=Africa/Freetown python -u experiments/e9_dispatch.py $SL sierra_leone 2>&1 | tee sl_e9.log
echo "== $(date +%H:%M) export model"
python scripts/export_v0.py 2>&1 | tee export_v0.log
echo "== $(date +%H:%M) E6/E10 Accra subset"
GRIDFAIL_TZ=Africa/Accra GRIDFAIL_MAXSITES=300 GRIDFAIL_STRIDE=24 GRIDFAIL_TEST_STRIDE=4 python -u experiments/e6_e10.py $AC accra_sub 2>&1 | tee accra_e6.log
echo "== $(date +%H:%M) E9 Accra subset"
GRIDFAIL_TZ=Africa/Accra GRIDFAIL_MAXSITES=300 python -u experiments/e9_dispatch.py $AC accra_sub 2>&1 | tee accra_e9.log
echo "== $(date +%H:%M) figures"
python scripts/make_figures.py 2>&1 | tee figs.log
echo "== DONE $(date +%H:%M)"
