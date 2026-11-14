#!/bin/bash
# Leakage control for E12: voltage features lagged by 1 extra bin (30 min stale). Sierra Leone + Accra subset. ~8 min.
cd /Users/incognito/Development/gridfail-work/gridfail || exit 1
source .venv/bin/activate
export PYTHONPATH=src KMP_DUPLICATE_LIB_OK=TRUE GRIDFAIL_VLAG=1 GRIDFAIL_HS=2,12
SL="data/derived/nline_sierra-leone_bins.pkl data/derived/nline_sierra-leone_devices.csv"
AC="data/derived/nline_ghana_bins.pkl data/derived/nline_ghana_devices.csv"
GRIDFAIL_TZ=Africa/Freetown python -u experiments/e12_voltage.py $SL data/derived/sierra_leone_volt.pkl sierra_leone_lag1 2>&1 | tee sl_lag1.log | grep -E "median BSS|Error|Traceback"
GRIDFAIL_TZ=Africa/Accra GRIDFAIL_MAXSITES=300 GRIDFAIL_STRIDE=24 python -u experiments/e12_voltage.py $AC data/derived/accra_volt.pkl accra_sub_lag1 2>&1 | tee accra_lag1.log | grep -E "median BSS|Error|Traceback"
