#!/bin/bash
# E11 cross-site contagion (D52). Usage: bash run_all.sh   (progress shows on screen and in run_all.log)
cd /Users/incognito/Development/gridfail-work/gridfail || exit 1
source .venv/bin/activate
export PYTHONPATH=src KMP_DUPLICATE_LIB_OK=TRUE
UP="data/derived/esmi_uttar_pradesh_bins.pkl data/derived/esmi_uttar_pradesh_devices.csv"
SL="data/derived/nline_sierra-leone_bins.pkl data/derived/nline_sierra-leone_devices.csv"
AC="data/derived/nline_ghana_bins.pkl data/derived/nline_ghana_devices.csv"
SILENT=${SILENT:-600}     # seconds without a new log line before a step is declared hung
N=3; I=0; RESULT=""
step() {   # step <label> <logfile> <env...> -- <command...>
  label=$1; logf=$2; shift 2; I=$((I+1)); : > $logf
  echo "[$(date +%H:%M)] STEP $I/$N START  $label"
  ( eval "$@" ) > $logf 2>&1 &
  pid=$!; t0=$(date +%s); pat=$(echo "$1" | grep -o "[a-z]*/[a-z0-9_]*\.py" | head -n 1)
  while kill -0 $pid 2>/dev/null; do
    sleep 60
    now=$(date +%s); age=$(( now - $(stat -f %m $logf) ))
    echo "[$(date +%H:%M)] STEP $I/$N $label | running $(( (now-t0)/60 )) min | last output ${age}s ago | $(tail -n 1 $logf | cut -c1-90)"
    if [ $age -gt $SILENT ]; then
      echo "[$(date +%H:%M)] STEP $I/$N HUNG (no output for ${age}s) -> dumping stack to $logf and killing"
      pkill -USR1 -f "$pat" 2>/dev/null; sleep 3
      pkill -9 -f "$pat" 2>/dev/null; kill -9 $pid 2>/dev/null
      RESULT="$RESULT\n  HUNG   $label (see $logf)"; return
    fi
  done
  wait $pid; rc=$?
  if [ $rc -eq 0 ]; then echo "[$(date +%H:%M)] STEP $I/$N DONE   $label"; RESULT="$RESULT\n  ok     $label"
  else echo "[$(date +%H:%M)] STEP $I/$N FAILED (exit $rc) $label -> last lines of $logf:"; tail -n 8 $logf | cut -c1-160; RESULT="$RESULT\n  FAILED $label (see $logf)"; fi
}
step "E11 Sierra Leone"  sl_e11.log "GRIDFAIL_TZ=Africa/Freetown python -u experiments/e11_spatial.py $SL sierra_leone"
step "E11 Uttar Pradesh" up_e11.log "GRIDFAIL_TZ=Asia/Kolkata python -u experiments/e11_spatial.py $UP uttar_pradesh"
step "E11 Accra subset"  accra_e11.log "GRIDFAIL_TZ=Africa/Accra GRIDFAIL_MAXSITES=300 GRIDFAIL_STRIDE=24 python -u experiments/e11_spatial.py $AC accra_sub"
echo; echo "== FINISHED $(date +%H:%M). Summary:"; echo -e "$RESULT"
for f in sl_e11.log up_e11.log accra_e11.log; do echo "--- $f"; grep -E "median BSS" $f; done
