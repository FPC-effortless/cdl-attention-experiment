# WOYENGI-TRAIN-001 — engineering implementation

Status: proposed, **not scientifically admitted**. No real corpus, approved execution receipt or completed model fit is supplied. The eight calibration adapters include unchanged historical COG source (blob 31c3555521469425d884c700aed01b48c4fab50e from commit 99a97c1b2ff9c669f4e45356b02083d3bc29a621), exact nanoGPT model.py and MIT license at f08abb45bd2285627d17da16daea14dda7e7253e, and independent GRU/Liquid-style hybrid controls. The nanoGPT dimensions are recalibrated to 156 hidden, six heads and three layers at 1024 context to stay near 1.08M. The Liquid-style control is four layers C/S/C/G, not an official LFM3 model. 10M COG adapters remain gated; do not silently widen only FF layers or relabel historical models COG-040.

## Engineering verification

Run from this directory: `python -m unittest -v test_engineering` with Python 3.11+, NumPy, PyTorch 2.5+ and safetensors. Tests use only synthetic fixtures; do not rank models based on their outputs. Source data must be prepared outside this public repository. The CI workflow, if available, runs engineering tests only, not the 48-fit campaign.

## Corpus interface

Prepare a UTF-8 JSONL inventory with keys doc_id, dataset, revision (40/64 hex), license, category, split (train/dev only), split_group, near_group, text, sha256 (raw UTF-8 text). An external rights, deduplication and contamination review must provide review JSON with status APPROVED, fixture false, inventory_sha256, recipe_sha256, reviewer, rights_evidence, dedup_evidence, contamination_evidence, sources [{dataset,revision,license}]. The compiler verifies declared identities, rejects exact/near-group duplicates and cross-split groups; it does not discover near duplicates or authenticate the reviewer's authority. FineWeb-Edu is derived from FineWeb, so cross-source deduplication is essential; The Stack v2 is gated and access cannot be assumed. Do not use a fixture or relabeled data to bypass gates.

`python corpus.py --recipe recipe.json --inventory /private/docs.jsonl --review /private/review.json --out /private/pack`

The pack includes non-overlapping scored train windows, per-stage exact integer quotas, paired seed orders with identical multisets, all dev targets including tails and hash-locked files. No full scientific training can begin without authorized real data and resource review. Initial sampling is without replacement per seed; insufficient eligible windows fail closed.

## Trainer interface

`python train.py --recipe recipe.json --data /private/pack --campaign /private/campaign.json --admission /private/admission.json --run-id HH_staged_ce_9001 --out /private/run --device cpu`

One externally authorized campaign receipt binds status APPROVED, campaign_id, recipe_sha256, pack_sha256 (manifest.json), code (train.code_lock()), device, microbatch, threads, reviewer, compute_authority, resource_receipt, shared peak_lr and max_updates across all 48 arms. Each run receipt binds status APPROVED, run_id, campaign_sha256, reviewer and resource_receipt. This forces each run to use the same immutable campaign recipe when the independent reviewer checks one common campaign hash. JSON validation is not a signature or an authorization service; independent final aggregation must reject runs using another campaign. A checkpoint at the final update can resume finalization. Category IDs and document index allow recounting stage quotas and split accounting from the pack. The trainer locks inputs, records actual targets and gradients, uses AdamW and linear warmup/stable/linear decay, checkpoints every 1024 updates with hashes, and supports explicit verified --resume checkpoint path. FP32 only; GPU parity, throughput, exact full resume, independent evaluator and terminal archive restore must be validated before scientific admission. DEV is not sealed evaluation. No dataset rights review, public benchmark contamination check, full campaign or paid job is implied. Final evaluation and distillation are still gated.
