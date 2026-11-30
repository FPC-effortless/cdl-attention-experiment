#!/bin/bash
set -o pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for a in delta factor_delta ridge factor_ridge; do for s in 5101 5107 5113; do printf '%s %s\n' "$a" "$s"; done; done | xargs -n2 -P4 bash -c 'python refine.py --arm "$0" --seed "$1" > "c-$0-$1.log" 2>&1'
echo $? > c_driver.status
