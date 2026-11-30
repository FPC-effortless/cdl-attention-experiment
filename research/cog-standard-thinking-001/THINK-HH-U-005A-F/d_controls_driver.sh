#!/bin/bash
set -o pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for a in attention attn_recency; do for s in 5101 5107 5113; do printf '%s %s\n' "$a" "$s"; done; done | xargs -n2 -P3 bash -c 'python d_controls.py --arm "$0" --seed "$1" > "dcontrol-$0-$1.log" 2>&1'
echo $? > d_controls.status
