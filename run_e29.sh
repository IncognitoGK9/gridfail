#!/bin/bash
# E29 SER formula, DEV window only. Quick check on 60 Sierra Leone sites first. About 10 min. Log run_e29.log, last line FINISHED hh:mm.
cd /Users/incognito/Development/gridfail-work/gridfail || exit 1
source .venv/bin/activate
export GRIDFAIL_ONLYUP=1 GRIDFAIL_COMPACT=1 PYTHONWARNINGS=ignore
f() { grep "n=\|factor\|scored\|Error\|Traceback\|File \"\|raise " | cut -c1-420; }
{
  echo "##### quick check"
  GRIDFAIL_MAXSITES=60 GRIDFAIL_TZ=Africa/Freetown python -u experiments/e29_ser.py data/derived/nline_sierra-leone_bins.pkl data/derived/nline_sierra-leone_devices.csv smoke > raw_e29_smoke.log 2>&1
  if grep -q Traceback raw_e29_smoke.log; then f < raw_e29_smoke.log | tail -6; echo "STOPPED: quick check failed"; echo "FINISHED $(date +%H:%M)"; exit 1; fi
  echo ok
  GRIDFAIL_TZ=Africa/Freetown python -u experiments/e29_ser.py data/derived/nline_sierra-leone_bins.pkl data/derived/nline_sierra-leone_devices.csv e29_sl > raw_e29_sl.log 2>&1; f < raw_e29_sl.log | sed "s/^/SL /"
  GRIDFAIL_TZ=Asia/Kolkata python -u experiments/e29_ser.py data/derived/esmi_uttar_pradesh_bins.pkl data/derived/esmi_uttar_pradesh_devices.csv e29_up > raw_e29_up.log 2>&1; f < raw_e29_up.log | sed "s/^/UP /"
  GRIDFAIL_TZ=Africa/Accra GRIDFAIL_MAXSITES=300 GRIDFAIL_STRIDE=24 python -u experiments/e29_ser.py data/derived/nline_ghana_bins.pkl data/derived/nline_ghana_devices.csv e29_accra > raw_e29_accra.log 2>&1; f < raw_e29_accra.log | sed "s/^/ACCRA /"
  echo "FINISHED $(date +%H:%M)"
} 2>&1 | tee run_e29.log
