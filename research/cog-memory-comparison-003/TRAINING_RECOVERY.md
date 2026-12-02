# Exact training data recovered; Kaggle execution preflight

The original training tape is available locally and byte-verified. Data reconstruction made no model updates. The user subsequently approved the prepared private continuation experiment, which was submitted once as kernel ID 148964535, version 1; its receipt is recorded below. Submission and provider RUNNING status do not by themselves establish optimizer progress or completed training.

## Verified reconstruction

| Item | Result |
|---|---|
| Tape path | `training_recovery/packed/stream.u16` |
| Tape bytes | 924,588,878 |
| Tokens | 462,294,439 uint16 tokens |
| Supervised targets | 462,294,438 |
| Tape SHA-256 | `6f77f51e4a9f1bbfe1a9ee43c57af97ad5e7f3a819a2ed324510f5ce63894915` |
| Manifest SHA-256 | `cc686a89e123bd8c6e0f6ddb0b6efab64655a1e2f35909d14f328c4dc10106e0` |
| Development SHA-256 | `988970f0dd53bc8b4b80bc045d749d0e3f3a761e1c9dfa12aaa0acf1139a1d91` |
| Reserved final array SHA-256 | `a013c67a3859700d7570027ce2f38be880db42f1e639aefa43f3e09dfe85c08d` |

The downloaded raw training stream passed SHA-256 `c5cf5e22ff13614e830afbe61a99fbcbe8bcb7dd72252b989fa1117a368d401f`. Raw validation and tokenizer hashes matched the original packer. Packing reproduced 2,112,888 training stories and 6,601 validation-overlap exclusions. It used the exact copied packer, tokenizers 0.21.4, the existing exact tokenizer and original held-out identity lists. The entire manifest matched byte-for-byte after regeneration, not just selected fields.

Recovery completed in 211.31 seconds. `training_recovery/recover.py`, `setup_receipt.json`, `status.json`, `pack.log` and `recovery_run.log` preserve the commands, identity checks and terminal result. The raw training stream was piped through the packer, not retained as an additional multi-gigabyte file. The final panel was generated and hash-checked as part of exact reproduction; it was not scored or used to train a model.

Pinned sources, identical to the archived Kaggle launcher:

- Dataset revision: `https://huggingface.co/datasets/roneneldan/TinyStories/resolve/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/`.
- Files: `TinyStories-train.txt`, `TinyStories-valid.txt`.
- Tokenizer revision: `https://huggingface.co/roneneldan/TinyStories-1M/resolve/77f1b168e219585646439073245fe87e56b3023e/tokenizer.json`.

The full tape is reproducible staging data. Keep its path out of a public Git blob upload and avoid accidentally embedding it in a small code evidence bundle. The recipe and integrity receipts suffice to reconstruct it; a separate deliberate dataset archive can preserve the large bytes if needed.

## Read-only Kaggle preflight

The user's existing Library credential was located by its exact filename and used through Kaggle's official CLI/SDK. Credential bytes and unrelated private-project metadata are outside this evidence directory and must not be packaged or published. Authentication succeeded. No job was launched, cancelled or modified.

At the recorded check:

- GPU quota: **108,000 seconds (30 hours) allowed**, 67,800.468 seconds used, zero reserved; **40,199.532 seconds (about 11.17 hours) remaining**.
- TPU quota: 72,000 seconds allowed, zero used/reserved. The current source launcher is CUDA-based and has not been qualified for TPU.
- Quota refresh: `2026-12-05T00:00:00Z`.
- Pay-to-scale disabled in the provider response.
- Most recent 100 account kernels: 95 COMPLETE, three ERROR, two status queries failed. None of the 98 resolved statuses was running. The two unknown statuses and interactive sessions prevent claiming a complete idle-account inventory.
- Relevant COG Liquid timing, Thinking COG TinyStories and the three COG-040 TinyStories kernels were all COMPLETE.

Receipts are `kaggle_preflight.json` and **`kaggle_quota_seconds.json`**. Use the latter's numeric seconds for planning. The SDK's generic JSON duration rendering in `kaggle_quota.json` is misleading: it drops whole days from a duration (30h rendered as 21,600s) and rendered the fractional used duration malformed. The official CLI itself computes quota using `duration.total_seconds()`; the corrected receipt follows that same method. The earlier serialized interpretation must not be used as a six-hour allowance or an exhaustion claim.

Remaining weekly quota is not a reservation or guarantee that a specific accelerator pair will be scheduled. Recheck before submission and capture the provider's actual accelerator allocation, job ID and quota accounting.

## Reusable execution route

The archived seed-8242 launcher rebuilds the same tape in Kaggle, verifies all identities, and runs COG and its GPT-Neo control on separate T4s. Its archived metadata has GPU and Internet enabled and no persistent dataset dependency. It requires exactly two Tesla T4 devices and PyTorch 2.11.0+cu130; this is a historical environment requirement, not proof of what a new session will allocate.

For the new comparison operator, reuse the data reconstruction and source/checkpoint provenance checks, but create a fresh study/kernel identity. Do not resume or overwrite the completed old kernels, silently reuse their run counts, or claim their results authenticate the new extension. Check the new model's CUDA/autograd and causal multi-read behavior before paying for the full matched comparison. The user's proposed multi-arm/three-seed study requires an explicit exposure and accelerator budget; all arms must see the same source-qualified training order and evaluation protocol.

GitHub's current main workflows include generic syntax CI and an old branch-specific acquisition replay, not a ready-made launcher for this new memory comparison. No workflow was dispatched. Kaggle is the presently authenticated accelerator route; local CPU training data is now unblocked.

## Concrete prepared job and blocked submission

The launch folder contains a reviewable private four-arm continuation job, `eweewee2/cog-native-memory-compare-003-9401`. It compares original COG, independent reads, pair comparisons, and wider independent reads, each with the same seed-8242 pretrained checkpoint, continuation seed 9401, and 8,192 × 4,096 = 33,554,432 additional training targets. This is one exploratory continuation seed. GPU 0 alternates original/pairs and GPU 1 independent/wider in fixed 2,048-step stages, with immutable 1,024-step checkpoints for common-exposure comparisons after any partial run.

The required checkpoint was independently downloaded from the completed source kernel and verified: 46,253,693 bytes, SHA-256 `54f5195d2f7f9b09055810f10a1f4eb1e2d81ce983939ec1bccb0963093305e9`. The source kernel output mount avoids creating another private dataset. The gate requires two T4 devices, the specified CUDA runtime, and passing CUDA correctness checks before corpus reconstruction and scientific optimizer updates.

The proposed kernel has a 4.5-hour provider timeout, graceful stopping at 4.25 hours, hard child-process stopping at approximately 4.42 hours, and no paid scaling. A conservative quota allowance is at most 9 GPU-hours. The script and small explicit source payload would be sent to Kaggle; credentials remain external and are never included. Model checkpoints, exposure receipts, logs and source hashes remain in the private kernel output.

Automatic approval review rejected the attempted execution because the concrete external private-code transfer and substantial quota consumption were not explicitly authorized in the visible user request. No retry or alternate submission route was used. The local submission helper's pre-push attempt marker and API response receipt are both absent; it did not reach `kernels_push`. The rejection and read-only custody check are recorded in `launch/APPROVAL_BLOCK.json`. The user subsequently explicitly approved this concrete private experiment. The unchanged final payload was submitted once as kernel ID 148964535, version 1, at https://www.kaggle.com/code/eweewee2/cog-native-memory-compare-003-9401. `launch/APPROVAL_RESOLUTION.json` records approval and `launch/LAUNCH_RECEIPT.json` preserves the API response before status polling. Submission alone is not evidence of completed optimizer updates.
