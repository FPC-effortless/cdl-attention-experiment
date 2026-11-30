#!/bin/bash
cd /mnt/data/think005/work
(for a in delta24 delta64 attention attn_recency; do for s in 5101 5107 5113; do echo "$a $s"; done; done) | xargs -P 5 -n 2 bash -c 'OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python extend.py --arm "$0" --seed "$1" >"ext-$0-$1.log" 2>&1'
echo $? >ext_driver.status
