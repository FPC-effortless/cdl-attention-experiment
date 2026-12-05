#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data
for part in train dev test; do
 curl -fsSL --max-time 35 "https://raw.githubusercontent.com/UniversalDependencies/UD_English-EWT/r1.2/en-ud-$part.conllu" -o "data/en-ud-$part.conllu"
done
sha256sum -c <<'HASH'
679dcc500e4a8a5cf13853928d5185580d087d4266a96069a1ee89c6116cfa27  data/en-ud-dev.conllu
369f2b77ce7f625251aeedd7e362e1aa503f14b956fa5ece9cb1b51036394919  data/en-ud-test.conllu
4199e447ec4902a26b3b1550375e359a3f9908fcb0bebe02ae2bc37997a9d3ab  data/en-ud-train.conllu
HASH
