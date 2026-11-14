#!/bin/bash
# Waits for running E30 jobs, then runs the reduced E30 control set, the E29 dose-response and the E25 positive control. From the repository root.
cd "$(dirname "$0")/../.."; export PYTHONPATH=src PYTHONWARNINGS=ignore GRIDFAIL_ONLYUP=1 GRIDFAIL_TZ=Africa/Freetown OMP_NUM_THREADS=1
while pgrep -f e30_coldstart > /dev/null; do sleep 10; done
e30() { name=$1; shift
  [ -f docs/results/sy_${name}_e30_24h_sites.csv ] && return 0
  [ -f data/synth/${name}_bins.pkl ] || python3 experiments/synth2_make.py data/synth/$name "$@" > logs/make_$name.log 2>&1
  python3 -u experiments/e30_coldstart.py data/synth/${name}_bins.pkl data/synth/${name}_devices.csv sy_$name > logs/e30_$name.log 2>&1; }
e29() { b=$1; s=$2; name=st_b${b}_s${s}
  [ -f docs/results/e29syn_b${b}_s${s}_e29_dev_24h_sites.csv ] && return 0
  [ -f data/synth/${name}_bins.pkl ] || python3 experiments/synth2_make.py data/synth/$name --beta $b --gamma $b --seed $s > logs/make_$name.log 2>&1
  python3 -u experiments/e29_ser.py data/synth/${name}_bins.pkl data/synth/${name}_devices.csv e29syn_b${b}_s${s} > logs/e29_b${b}_s${s}.log 2>&1; }
e25() { tag=$1; f=$2
  [ -f docs/results/${tag}_e21e25_24h_sites.csv ] && return 0
  python3 -u experiments/e21_e25.py data/synth/${f}_bins.pkl data/synth/${f}_devices.csv $tag > logs/e25_$tag.log 2>&1; }
export -f e30 e29 e25
printf '%s\n' "cov1_s0 --cov 1 --seed 0" "null_s3 --seed 3" "cov1_s1 --cov 1 --seed 1" "null_s4 --seed 4" "arch1_s0 --arch 1 --seed 0" "null_s5 --seed 5" "cov1_s2 --cov 1 --seed 2" "arch1_s1 --arch 1 --seed 1" | xargs -P2 -L1 bash -c 'e30 "$@"' _
echo E30DONE $(date +%H:%M) > logs/e30_controls_done.txt
for s in 0 1 2 3; do for b in 0 0.05 0.1 0.2 0.4 1; do echo "$b $s"; done; done | xargs -P2 -L1 bash -c 'e29 "$@"' _
echo E29DONE $(date +%H:%M) > logs/e29_dose_done.txt
python3 experiments/synth2_make.py data/synth/st_b1_a05_s0 --beta 1 --gamma 1 --alpha 0.5 --seed 0 > logs/make_st_b1_a05_s0.log 2>&1
printf '%s\n' "e21syn_planted st_b1_a05_s0" "e21syn_null null_s0" | xargs -P2 -L1 bash -c 'e25 "$@"' _
echo ALLDONE $(date +%H:%M) > logs/controls2_done.txt
