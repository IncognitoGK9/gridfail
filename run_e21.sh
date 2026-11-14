#!/bin/bash
# E21 (hidden schedule) + E25 (co-failure map). Quick plumbing check first, then Sierra Leone, UP, Accra subset. About 20-30 min.
# Raw logs raw_e21_<src>.log; summary run_e21.log; last line "FINISHED hh:mm".
cd /Users/incognito/Development/gridfail-work/gridfail || exit 1
source .venv/bin/activate
export GRIDFAIL_ONLYUP=1 GRIDFAIL_COMPACT=1 PYTHONWARNINGS=ignore
f() { grep "n=\|graph\|onset\|Error\|Traceback\|File \"\|raise " | cut -c1-400; }
{
  echo "##### plumbing check (stub, 40 sites)"
  GRIDFAIL_STUB=1 GRIDFAIL_MAXSITES=40 GRIDFAIL_TZ=Africa/Freetown python -u experiments/e21_e25.py data/derived/nline_sierra-leone_bins.pkl data/derived/nline_sierra-leone_devices.csv smoke > raw_e21_smoke.log 2>&1; f < raw_e21_smoke.log | tail -8
  if grep -q Traceback raw_e21_smoke.log; then echo "STOPPED: plumbing check failed"; echo "FINISHED $(date +%H:%M)"; exit 1; fi
  GRIDFAIL_TZ=Africa/Freetown python -u experiments/e21_e25.py data/derived/nline_sierra-leone_bins.pkl data/derived/nline_sierra-leone_devices.csv e21_sl > raw_e21_sl.log 2>&1; f < raw_e21_sl.log | sed "s/^/SL /"
  GRIDFAIL_TZ=Asia/Kolkata python -u experiments/e21_e25.py data/derived/esmi_uttar_pradesh_bins.pkl data/derived/esmi_uttar_pradesh_devices.csv e21_up > raw_e21_up.log 2>&1; f < raw_e21_up.log | sed "s/^/UP /"
  GRIDFAIL_TZ=Africa/Accra GRIDFAIL_MAXSITES=300 GRIDFAIL_STRIDE=24 python -u experiments/e21_e25.py data/derived/nline_ghana_bins.pkl data/derived/nline_ghana_devices.csv e21_accra > raw_e21_accra.log 2>&1; f < raw_e21_accra.log | sed "s/^/ACCRA /"
  echo "FINISHED $(date +%H:%M)"
} 2>&1 | tee run_e21.log
