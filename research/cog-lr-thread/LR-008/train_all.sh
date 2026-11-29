#!/bin/bash
cd /mnt/data/cog_lr_008
printf '%s\n' 'delta 8101' 'sum 8101' 'gru 8101' 'attention 8101' 'delta 8102' 'sum 8102' 'gru 8102' 'attention 8102' 'delta 8103' 'sum 8103' 'gru 8103' 'attention 8103' | xargs -P4 -n2 sh -c 'OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -u run008.py --kind "$0" --seed "$1" > "${0}_${1}.log" 2>&1'
echo $? > done.status
