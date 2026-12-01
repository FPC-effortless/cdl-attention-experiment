#!/bin/bash
set -euo pipefail
for seed in 1001 1002; do for arm in HHconv UAconv A0 GRU; do echo "$arm mean_factor $seed"; done; echo "HHconv mean_flat $seed"; done | xargs -P 4 -n 3 bash -c 'OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python run_v2.py --arm "$0" --variant "$1" --seed "$2" > logs/"$0-$1-$2".log 2>&1'
