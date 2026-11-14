#!/bin/bash
# E16 ablation: which recency features carry the E14 gain? Sierra Leone + UP, up-origins only. About 8 min.
cd /Users/incognito/Development/gridfail-work/gridfail || exit 1
source .venv/bin/activate
export GRIDFAIL_ONLYUP=1 PYTHONWARNINGS=ignore
# rec columns: 0 last12h, 1 1d, 2 3d, 3 14d, 4 last-state, 5 since-down, 6 onsets14d
run() {  # label drop-list
  for src in sl up; do
    if [ $src = sl ]; then P="data/derived/nline_sierra-leone_bins.pkl data/derived/nline_sierra-leone_devices.csv"; TZV=Africa/Freetown; else P="data/derived/esmi_uttar_pradesh_bins.pkl data/derived/esmi_uttar_pradesh_devices.csv"; TZV=Asia/Kolkata; fi
    GRIDFAIL_TZ=$TZV GRIDFAIL_DROP="$2" python -u experiments/e14_e15.py $P abl_$src 2>&1 | grep "irregular n=" | grep -v E15 | sed "s/^/$1 $src /" | sed -E 's/median skill vs clim T\(3d-load table\) [+-][0-9.]+ //' | cut -c1-200
  done
}
run "full(none dropped)"      ""
run "no_12h"                  "0"
run "no_1d"                   "1"
run "no_3d"                   "2"
run "no_14d"                  "3"
run "no_state_since"          "4,5"
run "no_onsets"               "6"
run "only_14d"                "0,1,2,4,5,6"
run "only_windows(no_state)"  "4,5,6"
