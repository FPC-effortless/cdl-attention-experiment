#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python -c 'import torch; assert torch.cuda.is_available(), "CUDA GPU required"; print(torch.cuda.get_device_name())'
[[ -f wikitext103/manifest.json ]] || python train.py --prepare
for seed in 17 29 43; do
  for mode in native matched local cross centroid geo transformer; do
    out="runs/${mode}-${seed}-b32"
    python train.py --mode "$mode" --seed "$seed" --block 32 --out "$out" --resume
  done
  # Same token count and context length; isolate the communication cadence.
  for block in 128 256; do
    for mode in cross geo; do
      out="runs/${mode}-${seed}-b${block}"
      python train.py --mode "$mode" --seed "$seed" --block "$block" --out "$out" --resume
    done
  done
done
