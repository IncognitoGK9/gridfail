#!/bin/bash
# Synthetic cold-start controls for Paper 4. Usage: run_e30_controls.sh   (from the repository root)
cd "$(dirname "$0")/../.."; export PYTHONPATH=src PYTHONWARNINGS=ignore GRIDFAIL_ONLYUP=1 GRIDFAIL_TZ=Africa/Freetown OMP_NUM_THREADS=1
job() {  # name args...
  name=$1; shift
  [ -f docs/results/sy_${name}_e30_24h_sites.csv ] && return 0
  python3 experiments/synth2_make.py data/synth/$name "$@" > logs/make_$name.log 2>&1
  python3 -u experiments/e30_coldstart.py data/synth/${name}_bins.pkl data/synth/${name}_devices.csv sy_$name > logs/e30_$name.log 2>&1
}
export -f job
{
for s in 0 1 2 3 4 5 6 7; do echo "null_s$s --seed $s"; done
for s in 0 1 2 3; do echo "cov1_s$s --cov 1 --seed $s"; echo "arch1_s$s --arch 1 --seed $s"; done
} | xargs -P2 -L1 bash -c 'job "$@"' _
echo FINISHED $(date +%H:%M) > logs/e30_controls_done.txt
