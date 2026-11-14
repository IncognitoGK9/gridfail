#!/bin/bash
cd "$(dirname "$0")"; export PYTHONPATH=src PYTHONWARNINGS=ignore GRIDFAIL_ONLYUP=1
GRIDFAIL_TZ=Africa/Freetown python3 -u experiments/e30_coldstart.py data/derived/nline_sierra-leone_bins.pkl data/derived/nline_sierra-leone_devices.csv e30_sl > raw_e30_sl.log 2>&1
GRIDFAIL_TZ=Asia/Kolkata python3 -u experiments/e30_coldstart.py data/derived/esmi_uttar_pradesh_bins.pkl data/derived/esmi_uttar_pradesh_devices.csv e30_up > raw_e30_up.log 2>&1
echo FINISHED $(date +%H:%M) > e30_done.txt
