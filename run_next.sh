#!/bin/bash
# Chain: E17 compact model and full model, both with conformal recalibration and reserve-loss skill (q75, q90), up-origins only,
# Sierra Leone, UP, Accra subset. About 15-20 min. Writes run_next.log; last line is "FINISHED hh:mm" (the assistant polls it).
cd /Users/incognito/Development/gridfail-work/gridfail || exit 1
source .venv/bin/activate
export GRIDFAIL_ONLYUP=1 GRIDFAIL_CALIB=1 PYTHONWARNINGS=ignore
f() { grep "irregular n=\|regular n=\|conformal\|Error\|Traceback\|File \"\|raise " | grep -v E15 | sed -E 's/median skill vs clim T\(3d-load table\) [+-][0-9.]+ //' | cut -c1-330; }
run3() {  # label tag-prefix
  echo "##### $1"
  GRIDFAIL_TZ=Africa/Freetown python -u experiments/e14_e15.py data/derived/nline_sierra-leone_bins.pkl data/derived/nline_sierra-leone_devices.csv ${2}_sl > raw_${2}_sl.log 2>&1; f < raw_${2}_sl.log | sed "s/^/SL /"
  GRIDFAIL_TZ=Asia/Kolkata python -u experiments/e14_e15.py data/derived/esmi_uttar_pradesh_bins.pkl data/derived/esmi_uttar_pradesh_devices.csv ${2}_up > raw_${2}_up.log 2>&1; f < raw_${2}_up.log | sed "s/^/UP /"
  GRIDFAIL_TZ=Africa/Accra GRIDFAIL_MAXSITES=300 GRIDFAIL_STRIDE=24 python -u experiments/e14_e15.py data/derived/nline_ghana_bins.pkl data/derived/nline_ghana_devices.csv ${2}_accra > raw_${2}_accra.log 2>&1; f < raw_${2}_accra.log | sed "s/^/ACCRA /"
}
{
  GRIDFAIL_COMPACT=1 GRIDFAIL_DROP=0,4,5,6 run3 "COMPACT model (1d,3d,14d load + calendar + site mean)" ccal
  GRIDFAIL_DROP= run3 "FULL model (all recency features)" fcal
  echo "FINISHED $(date +%H:%M)"
} 2>&1 | tee run_next.log
