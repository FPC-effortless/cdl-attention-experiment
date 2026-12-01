# COG-Pixel research programme

**Status:** development research, not a qualified or production model. This branch is intended as a reviewable, transferable research workspace. No merge, deployment, paid compute or production-data rights admission is implied.

## Scientific question
Can a spatially adapted Native COG HH, Unified COG U or COG hybrid produce competitive, prompt-conditioned pixel-art assets with lower resource cost than matched GRU, GQA, PixelCNN and diffusion controls?

## Source identity
Historical REPAIR-009 model.py: commit `99a97c1b2ff9c669f4e45356b02083d3bc29a621`, path `research/math-repair-009/model.py`, Git blob `31c3555521469425d884c700aed01b48c4fab50e`, SHA-256 `eaf5ae7973957bc68330fe754a8aa6cdb1199189413fee6995aa749f809e75c8`. HH/U are historical research implementations, not the current canonical release.

## Historical evidence register
| ID | Original archive SHA-256 | Size bytes | Status |
| --- | --- | ---: | --- |
| PIXEL-001 | fda7df5cb553c8b388de5521dd18eae99c851610cdff514cee11b8206e0e6727 | 19992 | Local original verified; remote binary custody pending |
| PIXEL-002 | 7dd44a7b6b1e8ede4ae013420bfa23fcf09a03c9fdf019edc483d34673bf48bd | 76494696 | Local original verified; remote binary custody pending |
| PIXEL-003 | To be recorded after completion | | In execution; no result asserted here |

PIXEL-001: 9 approximately 1.7M architectures, raster/snake, 18/18 engineering configurations passed; no learned quality claim. Native carried state 3616 B vs GQA 262688 B; CPU canvas generation 357.9 ms vs 225.6 ms; GRU 188.3 ms and 1568 B. Random initialization; timing is not quality-matched.

PIXEL-002: original procedural corpus 1836 unique sprites (1336 train/194 seen-pair development/306 unseen-pair development), 6 families and hues, 19 palette entries including transparency. Six models HH/U/HHconv/UAconv/A0/GRU, two seeds 1001/1002, matched AdamW 96 updates, batch 8, 196608 target pixels per fit, total 2359296. Exact image reconstructions 0/576, 288/288 greedy canvases transparent. Max absolute wrong-hue foreground BPP change 2.733e-7. Spatial next-pixel loss advantage does not establish quality. This is development only; random panels unbalanced. Rule-based retrieval strong on shape; no GPU or real artwork.

PIXEL-003: frozen matched comparison of positional mean-pooled byte caption conditioning + factorized occupancy/colour vs historical model; HHconv mean-only ablation. 10 fits planned at historical exposure. Results and status must be recorded only after actual receipts.

## Continuation and handoff
1. Read repository AGENTS.md and research-specific rules, then this register and exact experiment records. Check source and data hashes before replay. Keep source, run configuration, data/order/seed, training receipts, metrics, checkpoints and unrestricted generations; retain negative results. Never replace historical records.
2. Use local CPU or GitHub Actions for bounded checks; Kaggle for substantial training only with verified quota, rights, source parity, compute authorization and exact run IDs. Do not expose credentials, private labels or protected test data.
3. For each experiment add a preregistered protocol, data rights and split receipt, source commit, parameter/exposure-matched GRU/GQA controls, resource receipts, raw outputs, aggregate results, checkpoint hashes, SHA256SUMS and a verified persistent archive URL. Save archive identity before attempting upload; verify bytes via readback. GitHub Actions artifacts expire and are not the sole archive.
4. Distinguish proposed, running, completed, failed, blocked, reviewed and promoted. Independent reviewer should replay metrics and check leakage, model identity, exposure and claims. Do not claim a training run without artifacts or merge/release without authority.
5. Next: diagnose conditioning by counterfactual hue and shape, require nonempty generation and improvements over matched controls, then longer exposure and balanced development panels; separate procedural diagnostics from real artistic quality. Add standalone PixelCNN, Mamba/SSM and discrete diffusion controls; test 17M and 170M only after evidence. Keep attention-free and hybrid tracks.
6. Pixel Art Atlas (https://huggingface.co/datasets/Angais/pixel-art-atlas-1.4m) is not admitted: archive ingestion and commercial rights review pending; the CC0 dedication cannot override other rights. Local runtime had no CUDA and DNS failure for external hosts. Do not treat the public data card as a verified local dataset.

**Custody warning:** The original archives above are preserved in the conversation, but not yet confirmed in GitHub. A source/summary commit is not full historical custody. Do not close archival work until the original binary archives have been uploaded and their SHA-256 readback verified.

## 2026-12-01 research checkpoint
- Durable continuation ledger: [#158](https://github.com/FPC-effortless/cdl-attention-experiment/issues/158).
- PIXEL-003 completed: 10 fits; 1,966,080 target presentations; 10 reloaded checkpoint audits and 40 metric checks; zero nonempty greedy and zero exact sampled images. Caption intervention has measurable but weak sensitivity. No scientific promotion.
- Verified immutable source/results commit: c596a9d70313088423625f89536c1bee32864043; 160/160 inventoried Git blobs match. The raw output ZIP contains 92 files. Local restore verifies all 248 non-checkpoint manifest entries (137 + 111), with 22 original checkpoint files still missing from GitHub. Read REPLAY.md and AGENTS.md. The original large archive custody tasks remain open; do not infer that they were uploaded.
