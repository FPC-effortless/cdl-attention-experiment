#!/usr/bin/env bash
set -euo pipefail
: "${1:?usage: replay.sh PYTHON STORE_RESTORED_COG STORE_RESTORED_ATTENTION WIKITEXT_ARCHIVE}"
cd -- "$(dirname -- "$0")"
exec "$1" verify_restore.py --cog "$2" --attention "$3" --corpus "$4" \
  --cog-sha256 758d943e6d680c5e40eba424c1308a6869c216c840d20a47c6e096d8e346e839 \
  --attention-sha256 a7a0a3245698a1d79849c20087f3028c3bcbf59d712135b7a466249936e7fd49 \
  --step 2400 --optimizer-step 4200
