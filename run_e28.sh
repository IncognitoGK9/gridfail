#!/bin/bash
# E28 stress-exposure model, DEV window only (first 3 test months). Plumbing check first. About 10 min. Log run_e28.log, last line FINISHED hh:mm.
cd /Users/incognito/Development/gridfail-work/gridfail || exit 1
source .venv/bin/activate
export GRIDFAIL_ONLYUP=1 GRIDFAIL_COMPACT=1 PYTHONWARNINGS=ignore
f() { grep "n=\|Error\|Traceback\|File \"\|raise " | cut -c1-330; }
{
  echo "##### plumbing check"
  GRIDFAIL_STUB=1 GRIDFAIL_MAXSITES=40 GRIDFAIL_TZ=Africa/Freetown python -u experiments/e28_stress.py data/derived/nline_sierra-leone_bins.pkl data/derived/nline_sierra-leone_devices.csv smoke > raw_e28_smoke.log 2>&1
  if grep -q Traceback raw_e28_smoke.log; then f < raw_e28_smoke.log | tail -6; echo "STOPPED: plumbing check failed"; echo "FINISHED $(date +%H:%M)"; exit 1; fi
  echo ok
  GRIDFAIL_TZ=Africa/Freetown python -u experiments/e28_stress.py data/derived/nline_sierra-leone_bins.pkl data/derived/nline_sierra-leone_devices.csv e28_sl > raw_e28_sl.log 2>&1; f < raw_e28_sl.log | sed "s/^/SL /"
  GRIDFAIL_TZ=Asia/Kolkata python -u experiments/e28_stress.py data/derived/esmi_uttar_pradesh_bins.pkl data/derived/esmi_uttar_pradesh_devices.csv e28_up > raw_e28_up.log 2>&1; f < raw_e28_up.log | sed "s/^/UP /"
  GRIDFAIL_TZ=Africa/Accra GRIDFAIL_MAXSITES=300 GRIDFAIL_STRIDE=24 python -u experiments/e28_stress.py data/derived/nline_ghana_bins.pkl data/derived/nline_ghana_devices.csv e28_accra > raw_e28_accra.log 2>&1; f < raw_e28_accra.log | sed "s/^/ACCRA /"
  echo "FINISHED $(date +%H:%M)"
} 2>&1 | tee run_e28.log
