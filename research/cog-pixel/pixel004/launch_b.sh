#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source_dir=${1:?PIXEL-003 directory}
mkdir -p logs_b runs_b
for seed in 1001 1002; do for arm in HHconv UAconv A0 GRU; do echo "$arm $seed"; done; done | xargs -P4 -n2 bash -c 'OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python train_direct.py --source "$0" --out runs_b --arm "$1" --seed "$2" > "logs_b/$1-$2.log" 2>&1' "$source_dir"
