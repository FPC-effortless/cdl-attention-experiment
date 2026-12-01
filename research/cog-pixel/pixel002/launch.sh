#!/bin/bash
set -euo pipefail
for seed in 1001 1002; do for arm in HH U HHconv UAconv A0 GRU; do echo "$arm $seed"; done; done | xargs -P 4 -n 2 bash -c 'OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python run_diag.py --arm "$0" --seed "$1" --steps 96 --batch 8 > logs/"$0-$1".log 2>&1'
