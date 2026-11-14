#!/bin/bash
# Run from the gridfail repo root on the laptop:  bash paper4/scripts/run_remaining_laptop.sh
# Skips anything whose result file already exists, so it is safe to stop and restart.
cd "$(dirname "$0")/../.."
export PYTHONPATH=src PYTHONWARNINGS=ignore GRIDFAIL_ONLYUP=1 GRIDFAIL_TZ=Africa/Freetown OMP_NUM_THREADS=1
mkdir -p logs data/synth
P=${P:-$(python3 -c "import os;print(max(1,os.cpu_count()-1))")}
echo "running $P jobs in parallel"
e30() { name=$1; shift
  [ -f docs/results/sy_${name}_e30_24h_sites.csv ] && return 0
  [ -f data/synth/${name}_bins.pkl ] || python3 experiments/synth2_make.py data/synth/$name "$@" > logs/make_$name.log 2>&1
  python3 -u experiments/e30_coldstart.py data/synth/${name}_bins.pkl data/synth/${name}_devices.csv sy_$name > logs/e30_$name.log 2>&1; echo done e30 $name; }
e29() { b=$1; s=$2; name=st_b${b}_s${s}
  [ -f docs/results/e29syn_b${b}_s${s}_e29_dev_24h_sites.csv ] && return 0
  [ -f data/synth/${name}_bins.pkl ] || python3 experiments/synth2_make.py data/synth/$name --beta $b --gamma $b --seed $s > logs/make_$name.log 2>&1
  python3 -u experiments/e29_ser.py data/synth/${name}_bins.pkl data/synth/${name}_devices.csv e29syn_b${b}_s${s} > logs/e29_b${b}_s${s}.log 2>&1; echo done e29 $b $s; }
e25() { tag=$1; f=$2
  [ -f docs/results/${tag}_e21e25_24h_sites.csv ] && return 0
  python3 -u experiments/e21_e25.py data/synth/${f}_bins.pkl data/synth/${f}_devices.csv $tag > logs/e25_$tag.log 2>&1; echo done e25 $tag; }
export -f e30 e29 e25
printf '%s\n' "cov1_s1 --cov 1 --seed 1" "null_s4 --seed 4" "arch1_s0 --arch 1 --seed 0" "null_s5 --seed 5" "cov1_s2 --cov 1 --seed 2" "arch1_s1 --arch 1 --seed 1" | xargs -P$P -L1 bash -c 'e30 "$@"' _
echo E30 FINISHED
for s in 0 1 2 3; do for b in 0 0.05 0.1 0.2 0.4 1; do echo "$b $s"; done; done | xargs -P$P -L1 bash -c 'e29 "$@"' _
echo E29 FINISHED
[ -f data/synth/st_b1_a05_s0_bins.pkl ] || python3 experiments/synth2_make.py data/synth/st_b1_a05_s0 --beta 1 --gamma 1 --alpha 0.5 --seed 0 > logs/make_st_b1_a05_s0.log 2>&1
printf '%s\n' "e21syn_planted st_b1_a05_s0" "e21syn_null null_s0" | xargs -P$P -L1 bash -c 'e25 "$@"' _
echo ALL FINISHED - now run: cd paper4/scripts && python3 a3_coldstart.py && python3 a4_detection.py && python3 a6_macros.py
