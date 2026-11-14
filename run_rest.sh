#!/bin/bash
# Resume chain: E6/E10 UP onward (run_overnight.sh died at 21:04 on 10 Nov with no error). Launch with nohup so closing Terminal does not kill it.
cd /Users/incognito/Development/gridfail-work/gridfail || exit 1
source .venv/bin/activate
uv pip install -q lightgbm scikit-learn matplotlib
export PYTHONPATH=src
mkdir -p docs/results
UP="data/derived/esmi_uttar_pradesh_bins.pkl data/derived/esmi_uttar_pradesh_devices.csv"
SL="data/derived/nline_sierra-leone_bins.pkl data/derived/nline_sierra-leone_devices.csv"
AC="data/derived/nline_ghana_bins.pkl data/derived/nline_ghana_devices.csv"
echo "== $(date +%H:%M) E6/E10 Sierra Leone"
GRIDFAIL_TZ=Africa/Freetown GRIDFAIL_STRIDE=4 GRIDFAIL_TEST_STRIDE=4 python -u experiments/e6_e10.py $SL sierra_leone > sl_e6.log 2>&1; echo "   exit=$? $(date +%H:%M) -> sl_e6.log"
echo "== $(date +%H:%M) E6/E10 Uttar Pradesh"
GRIDFAIL_TZ=Asia/Kolkata GRIDFAIL_STRIDE=4 GRIDFAIL_TEST_STRIDE=4 python -u experiments/e6_e10.py $UP uttar_pradesh > up_e6.log 2>&1; echo "   exit=$? $(date +%H:%M) -> up_e6.log"
echo "== $(date +%H:%M) E9 Uttar Pradesh"
GRIDFAIL_TZ=Asia/Kolkata python -u experiments/e9_dispatch.py $UP uttar_pradesh > up_e9.log 2>&1; echo "   exit=$? $(date +%H:%M) -> up_e9.log"
echo "== $(date +%H:%M) E9 Sierra Leone"
GRIDFAIL_TZ=Africa/Freetown python -u experiments/e9_dispatch.py $SL sierra_leone > sl_e9.log 2>&1; echo "   exit=$? $(date +%H:%M) -> sl_e9.log"
echo "== $(date +%H:%M) export model"
python scripts/export_v0.py > export_v0.log 2>&1; echo "   exit=$? $(date +%H:%M) -> export_v0.log"
echo "== $(date +%H:%M) E6/E10 Accra subset"
GRIDFAIL_TZ=Africa/Accra GRIDFAIL_MAXSITES=300 GRIDFAIL_STRIDE=24 GRIDFAIL_TEST_STRIDE=4 python -u experiments/e6_e10.py $AC accra_sub > accra_e6.log 2>&1; echo "   exit=$? $(date +%H:%M) -> accra_e6.log"
echo "== $(date +%H:%M) E9 Accra subset"
GRIDFAIL_TZ=Africa/Accra GRIDFAIL_MAXSITES=300 python -u experiments/e9_dispatch.py $AC accra_sub > accra_e9.log 2>&1; echo "   exit=$? $(date +%H:%M) -> accra_e9.log"
echo "== $(date +%H:%M) figures"
python scripts/make_figures.py > figs.log 2>&1; echo "   exit=$? $(date +%H:%M) -> figs.log"
echo "== DONE $(date +%H:%M)"
