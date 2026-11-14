#!/bin/bash
# Debug: capture the full output and exit code of the runs that were silent. About 1 minute.
cd /Users/incognito/Development/gridfail-work/gridfail || exit 1
source .venv/bin/activate
export GRIDFAIL_ONLYUP=1 PYTHONWARNINGS=ignore GRIDFAIL_TZ=Africa/Freetown
SL="data/derived/nline_sierra-leone_bins.pkl data/derived/nline_sierra-leone_devices.csv"
GRIDFAIL_CALIB=1 python -u experiments/e14_e15.py $SL dbg_full > dbg_full.log 2>&1; echo "full+calib exit $?" | tee -a dbg_exit.log
GRIDFAIL_COMPACT=1 GRIDFAIL_DROP=0,4,5,6 python -u experiments/e14_e15.py $SL dbg_compact > dbg_compact.log 2>&1; echo "compact exit $?" | tee -a dbg_exit.log
echo "FINISHED $(date +%H:%M)" | tee -a dbg_exit.log
