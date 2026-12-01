#!/usr/bin/env bash
# Authorized operator only; does not create or publish a release. No overwrite.
set -euo pipefail
repo=FPC-effortless/cdl-attention-experiment
tag=${1:?provide existing approved release tag}
src=$(realpath "${2:?provide original archive directory}")
command -v gh >/dev/null
readback=$(mktemp -d)
trap 'rm -rf "$readback"' EXIT
cat > "$readback/expected.sha256" <<'HASH'
fda7df5cb553c8b388de5521dd18eae99c851610cdff514cee11b8206e0e6727  COG_PIXEL_001_ENGINEERING.zip
7dd44a7b6b1e8ede4ae013420bfa23fcf09a03c9fdf019edc483d34673bf48bd  COG_PIXEL_002_EVIDENCE.zip
437ee1d8c16c0a7c4e371607e35a3f18b32af095ed4dcca9b174dd539fb8aac0  COG_PIXEL_003_EVIDENCE.zip
c0c0ca59a3680a684890de9bcaddb0f751e7f3ce26f406efcd249c02690a5209  COG_PIXEL_004_NONCHECKPOINT.zip
fa9310ba181eab110e76c1bb39b872c020ec5359b3128f675ecfc5e4bfd10651  COG_PIXEL_004_WEIGHTS_096.zip
2f0d3e5658beccd48a9b3402d64299aafd6327a961d4482536872c7804079e96  COG_PIXEL_004_WEIGHTS_192.zip
HASH
(cd "$src"; sha256sum -c "$readback/expected.sha256")
gh release view "$tag" --repo "$repo" --json tagName,isDraft,url,assets > "$readback/release-before.json"
# gh release upload without --clobber refuses existing assets.
while read -r digest name; do
  gh release upload "$tag" "$src/$name" --repo "$repo"
  gh release download "$tag" --repo "$repo" --pattern "$name" --dir "$readback"
  (cd "$readback"; printf '%s  %s\n' "$digest" "$name" | sha256sum -c -)
done < "$readback/expected.sha256"
(cd "$readback"; sha256sum -c expected.sha256)
gh release view "$tag" --repo "$repo" --json tagName,isDraft,url,assets
