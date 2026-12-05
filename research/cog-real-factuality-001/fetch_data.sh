#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data
pin=1b72dac1654e5391d222c658bd82293246eef6a1
for part in train test; do
  curl --fail --silent --show-error --location --retry 1 "https://huggingface.co/datasets/compling/event_factuality/resolve/$pin/data/$part-00000-of-00001.parquet" -o "data/$part.parquet"
done
sha256sum -c <<'HASH'
37316778ac2efd228cd456f947ef27729ee5457ce844b33b13336382bb3102c4  data/train.parquet
6939c7c980c4d11103903dde714e5ff610c5fe6cb35b5efb17030d00849dd4f5  data/test.parquet
HASH
