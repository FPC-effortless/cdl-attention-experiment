#!/bin/bash
cd /mnt/data/cog_lr_008
printf '%s\n' 'ridge 0' 'sum 0' 'delta 0' 'learned_delta 8201' 'learned_delta 8202' 'learned_delta 8203' | xargs -P4 -n2 sh -c 'OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -u run008b.py --kind "$0" --seed "$1" > "b_${0}_${1}.log" 2>&1'
echo $? > done_b.status
