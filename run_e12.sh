#!/bin/bash
# E12 voltage precursors (D52): build voltage bins, then test. Usage: bash run_all.sh   (progress shows on screen and in run_all.log)
cd /Users/incognito/Development/gridfail-work/gridfail || exit 1
source .venv/bin/activate
export PYTHONPATH=src KMP_DUPLICATE_LIB_OK=TRUE
UP="data/derived/esmi_uttar_pradesh_bins.pkl data/derived/esmi_uttar_pradesh_devices.csv"
SL="data/derived/nline_sierra-leone_bins.pkl data/derived/nline_sierra-leone_devices.csv"
AC="data/derived/nline_ghana_bins.pkl data/derived/nline_ghana_devices.csv"
SILENT=${SILENT:-1500}     # seconds without a new log line before a step is declared hung
N=6; I=0; RESULT=""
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
step "Voltage bins Sierra Leone"  sl_volt.log "python -u scripts/build_voltage.py nline sierra-leone data/derived/nline_sierra-leone_bins.pkl data/derived/sierra_leone_volt.pkl"
step "Voltage bins Accra"         ac_volt.log "python -u scripts/build_voltage.py nline ghana data/derived/nline_ghana_bins.pkl data/derived/accra_volt.pkl"
step "E12 Sierra Leone"  sl_e12.log "GRIDFAIL_TZ=Africa/Freetown python -u experiments/e12_voltage.py $SL data/derived/sierra_leone_volt.pkl sierra_leone"
step "E12 Accra subset"  accra_e12.log "GRIDFAIL_TZ=Africa/Accra GRIDFAIL_MAXSITES=300 GRIDFAIL_STRIDE=24 python -u experiments/e12_voltage.py $AC data/derived/accra_volt.pkl accra_sub"
step "Voltage bins Uttar Pradesh" up_volt.log "python -u scripts/build_voltage.py esmi 'Uttar Pradesh' data/derived/esmi_uttar_pradesh_bins.pkl data/derived/uttar_pradesh_volt.pkl"
step "E12 Uttar Pradesh" up_e12.log "GRIDFAIL_TZ=Asia/Kolkata python -u experiments/e12_voltage.py $UP data/derived/uttar_pradesh_volt.pkl uttar_pradesh"
echo; echo "== FINISHED $(date +%H:%M). Summary:"; echo -e "$RESULT"
for f in sl_e12.log accra_e12.log up_e12.log; do echo "--- $f"; grep -E "median BSS" $f | cut -c1-400; done
