#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for seed in 3811 3817 3829; do
 for kind in HH U; do for alpha in 0 2; do echo "$kind $alpha $seed joint"; done; done
done
