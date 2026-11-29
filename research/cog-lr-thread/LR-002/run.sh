#!/bin/bash
set -e
for arm in aux plain; do
  python experiment.py train "$1" "$arm" > "${1}_${arm}_train.log" 2>&1
  python experiment.py eval "$1" "$arm" > "${1}_${arm}_eval.log" 2>&1
done
