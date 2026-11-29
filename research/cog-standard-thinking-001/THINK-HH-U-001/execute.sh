#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
{ bash run.sh; for seed in 3811 3817 3829; do for kind in HH U; do echo "$kind 2 $seed direct"; done; done; } | xargs -P 4 -n 4 bash -c 'python experiment.py --kind "$0" --alpha "$1" --seed "$2" --objective "$3" > "logs/$0-a$1-$3-$2.log" 2>&1'
echo COMPLETE
