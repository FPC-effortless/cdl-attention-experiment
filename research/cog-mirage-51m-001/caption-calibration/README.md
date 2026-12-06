# COG-MIRAGE-51M caption calibration corpus

Each row names a real COCO image and one human caption. Both backbones use the same files. This release includes manifests, source fingerprints, independent verification and replay code. Original JPEGs are served by the upstream archive. The manifests include image-specific source license metadata. Review that metadata for the intended use.

## Materialize the corpus

Use Python 3.12 and enough free disk for the official train2017 ZIP, extracted retained JPEGs and expanded manifests. Run these commands from the unpacked release directory.

```bash
curl --fail --location --retry 3 --output train2017.zip https://s3.amazonaws.com/images.cocodataset.org/zips/train2017.zip
python materialize.py . train2017.zip corpus
```

The materializer checks the archive byte count and its SHA-256 when available, both manifest hashes and each retained JPEG hash. A successful run creates the corpus directory atomically. Use the pinned COG trainer and its dependencies to create its audit file.

```bash
python /path/to/cog-mirage-51m-001/pairs.py --root corpus --train corpus/train.jsonl --dev corpus/dev.jsonl --out corpus/trainer-audit.json
```

## Reproduce the scan

The original scan used Python 3.12, Pillow 13.0.0 and stream-unzip 0.0.101. From the unpacked release directory, use a fresh work directory.

```bash
python -m pip install Pillow==13.0.0 stream-unzip==0.0.101
mkdir -p inputs rebuilt
curl -fL --retry 3 -o inputs/annotations.zip https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip
curl -fL --retry 3 -o inputs/karpathy_val.json https://storage.googleapis.com/sfr-vision-language-research/datasets/coco_karpathy_val.json
curl -fL --retry 3 -o inputs/karpathy_test.json https://storage.googleapis.com/sfr-vision-language-research/datasets/coco_karpathy_test.json
python scan_images.py val2017 inputs
python scan_images.py train2017 inputs
python build_manifests.py inputs/annotations.zip inputs rebuilt
python verify_release.py rebuilt inputs inputs/annotations.zip
```

This release covers the committed prefix of an interrupted train archive scan. The release contains the exact scan databases and partial scan receipt in scan-evidence.zip. Extract those into inputs and omit both scan commands to reproduce this revision. Completing both scans builds a larger successor corpus with different digests. Image groups are split by pixel fingerprint. Exact checks cover bytes and decoded RGB, including dimensions. All official validation pixels are checked. Both Karpathy lists and three preflight IDs are excluded by ID. Only protected images actually scanned could also be checked for identical pixels under other IDs. Visually similar crops or re-encodings, overlaps with other benchmarks, and broader visual-language pretraining suitability need separate evaluation. The internal dev set supports recipe selection on this corpus. Keep final task evaluation separate.

## Model and exposure

The input contract comes from `research/cog-mirage-51m-001/pairs.py` in FPC-effortless/cdl-attention-experiment, revision ba7894f0b5783f5bb1e835f1ed1bb867767f703d. The trainer encodes native UTF-8 bytes. Verification reports the effect of the previous preflight's 128-byte caption limit, including one EOS target per caption. These figures describe one pass through each manifest. Epochs repeat both the images and captions. Use unique image count, total presentations and supervised targets separately when reporting a run.

COCO images also occur in other vision-language benchmarks. The internal split supports a matched backbone comparison within COCO. Claims on GQA, VQAv2, TextVQA or other downstream targets need a benchmark-specific overlap check. The released Mirage model's original pretraining exposure is unknown.
