# Data availability and provenance for native sparse COG 002

**A source-qualified language development panel is available locally.** No corpus download, credential access, training, or scoring was performed in this data audit.

## Verified local artifacts

| Artifact | Current local location | Verified identity |
|---|---|---|
| Original 192-story development panel | `/workspace/scratch/e75bf4abfd88/recovered/thinking8242/remote/cog040-current-tinystories/dev.npy` | SHA-256 `988970f0dd53bc8b4b80bc045d749d0e3f3a761e1c9dfa12aaa0acf1139a1d91`; 49,664 bytes; uint16 array, shape `[192,129]` |
| Adjacent original pack manifest | Same directory, `manifest.json` | SHA-256 `cc686a89e123bd8c6e0f6ddb0b6efab64655a1e2f35909d14f328c4dc10106e0`, identical to the recovered seed-8242 checkpoint's recorded manifest identity |
| Exact tokenizer | `/workspace/scratch/e75bf4abfd88/recovered/thinking8242/tokenizer.json` | SHA-256 `f6ed3d307010c244c22aeffbde05f419cf277c23e64cf98b673cac5449cfeff5`; 2,107,652 bytes |
| COG language-family checkpoint | `/workspace/scratch/95791f922ef6/source/replication/seed_8242/terminal/cog040-current-tinystories/cog-8242.resume.pt` | SHA-256 `54f5195d2f7f9b09055810f10a1f4eb1e2d81ce983939ec1bccb0963093305e9` |

The adapter in implementation 001 resolves the checkpoint path. The exact panel and matching manifest have now been copied into this package as `data/dev.npy` and `data/manifest.json`; both copied hashes were verified against the identities above. `data/COPY_RECEIPT.json` records source paths, destination paths, hashes and sizes. Source files were left unchanged. No raw text or tokenizer is necessary for evaluating the existing token IDs, and no tokenizer or training/final data was copied.

The development panel has **24,576 next-token targets**: each row supplies input tokens `[0:128]` and target tokens `[1:129]`. Its observed token IDs are within the model vocabulary (minimum 0, maximum 50,255). Do not use it for router fitting, calibration that consumes target outcomes, or parameter updates and then call the resulting score held-out.

## Relationship to the trained checkpoint

The verified pack manifest appears in the original replication archive already recovered under `source/replication/`. It records the exact development hash above, 192 development story identities, 384 separate final story identities, source/tokenizer hashes and training-tape hash. The checkpoint records 115,576,832 prediction targets and 28,217 updates for seed 8242; these are inherited training provenance, not new runs.

The audited packer `source/payload/tinystories_recipe_intake/full003_recovery/packer/pack.py` hashes normalized validation stories and excludes their matches from the training tape. The manifest records 6,601 validation-overlap exclusions and a final training stream containing 462,294,439 tokens. This audit inspected that source and its recorded manifest; it did not rebuild the complete training stream to independently recheck overlap removal.

Development selection uses RNG seed 8240, excludes the prior study's evaluation story IDs, and separates reserved final-story IDs from development IDs. The 192-story panel is **previously used development data**, not a new untouched confirmation set. This task has not loaded or scored the final panel.

## Reproduction target before sparse comparisons

The archived independently verified CPU receipt at `source/replication/seed_8242/verified/cog.cpu.json` reports the original checkpoint's mean development NLL as **2.5016981549561024 nats/target** on this exact panel. The archived GPU-side development receipt reports **2.501708272844553**. The small difference reflects the original recorded execution environments. A new run should first reproduce the original checkpoint's result within a declared numerical tolerance, then compare sparse variants on exactly the same story rows and targets, retaining all per-story losses.

The original evaluation script is `source/payload/tinystories_recipe_intake/current_fit/dev.py`. It runs the model in evaluation mode, computes full-vocabulary cross-entropy, and sums 128 targets per story. A sparse routing score without retraining would measure **zero-update conversion damage or preservation**, not learned sparse model quality. Dispatch variants that are functionally equivalent should first be checked by numerical parity; scoring each can be redundant.

## Data not present in the current checked locations

No `stream.u16` training tape was found by the scoped scratch search. The exact recorded training tape hash is `6f77f51e4a9f1bbfe1a9ee43c57af97ad5e7f3a819a2ed324510f5ce63894915`. Do not substitute the small development panel for training, invent training exposure, or call synthetic token fixtures language evaluations.

If reconstruction is later needed, the original launcher pins these public sources:

- Dataset revision: `https://huggingface.co/datasets/roneneldan/TinyStories/resolve/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/`, using `TinyStories-valid.txt` and `TinyStories-train.txt`.
- Tokenizer revision: `https://huggingface.co/roneneldan/TinyStories-1M/resolve/77f1b168e219585646439073245fe87e56b3023e/tokenizer.json`.
- Raw validation SHA-256: `94e431816c4cce81ff71e4408ff8d3bda9a42e8d2663986697c3954288cb38b4`.
- Raw training SHA-256: `c5cf5e22ff13614e830afbe61a99fbcbe8bcb7dd72252b989fa1117a368d401f`.

These URLs were read from the original launcher; this audit did not perform network retrieval or assert current network availability. The existing exact panel makes retrieval unnecessary for the next development evaluation.
