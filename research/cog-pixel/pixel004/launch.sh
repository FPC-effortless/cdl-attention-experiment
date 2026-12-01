#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source_dir=${1:?provide PIXEL-003 directory}
mkdir -p logs runs
find "$source_dir/runs" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' | sort | xargs -P4 -I{} bash -c 'OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python decode_audit.py --source "$1" --out runs --run "$2" > "logs/$2.log" 2>&1' _ "$source_dir" '{}'
