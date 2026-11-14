#!/bin/bash
# E17: compact auditable model (1 d, 3 d, 14 d load + calendar + site mean; 4-leaf monotone trees, 100 rounds) vs full Q1. Up-origins only. Ends with a FINISHED line.
cd /Users/incognito/Development/gridfail-work/gridfail || exit 1
source .venv/bin/activate
export GRIDFAIL_ONLYUP=1 GRIDFAIL_COMPACT=1 GRIDFAIL_DROP=0,4,5,6 PYTHONWARNINGS=ignore
f() { grep "irregular n=\|regular n=" | grep -v E15 | sed -E 's/median skill vs clim T\(3d-load table\) [+-][0-9.]+ //' | cut -c1-200; }
GRIDFAIL_TZ=Africa/Freetown python -u experiments/e14_e15.py data/derived/nline_sierra-leone_bins.pkl data/derived/nline_sierra-leone_devices.csv cmp_sl 2>&1 | f
GRIDFAIL_TZ=Asia/Kolkata python -u experiments/e14_e15.py data/derived/esmi_uttar_pradesh_bins.pkl data/derived/esmi_uttar_pradesh_devices.csv cmp_up 2>&1 | f
GRIDFAIL_TZ=Africa/Accra GRIDFAIL_MAXSITES=300 GRIDFAIL_STRIDE=24 python -u experiments/e14_e15.py data/derived/nline_ghana_bins.pkl data/derived/nline_ghana_devices.csv cmp_accra 2>&1 | f
echo "FINISHED $(date +%H:%M)"
