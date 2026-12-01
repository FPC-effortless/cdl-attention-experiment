# COG-TRI-001 — Native + Unified + full MHA

Status: new random-initialized reference implementation; engineering checks only. No trained release, COG-040 weight transplant, optimization, or winning architecture claimed.

## Lineage

- COG-040 branch pin `3e07bf2fb178b0fe6db72df8f8615042409bcc83`, `research/cog-kaggle-040/architecture.py`, `manifest.json`, `train.py`. COG-040 is a retrieval continuation, not an integrated language release. Its dynamic patch widens the *background* payload to 32 coordinates while retaining 8 symbolic slots of 8 coordinates and 24 continuous address coordinates.
- REPAIR-009 historical core: `research/math-repair-009/model.py` at that same commit, blob `31c3555521469425d884c700aed01b48c4fab50e`. Native includes recurrent scan, learned local roles, hard straight-through slot addressing, delta associative background memory, gated readout and FFN. Unified means Native plus the Side slow state and reflection. Unified is not an unrelated sequence operator.
- Layerwise HH/U structural search `832230478f5a2a59ca171ea5985b645e676f353f`, `research/hh-u-search-001/variants.py` and `TRAIN_PROTOCOL.md`.
- Exact COG-040 imported `scaled_models.py` was not recovered/validated against its manifest in this work. This is an explicit equation-level port of the inspected core and widening patch, not a bitwise reproduction or source-qualified COG-040 checkpoint load. The structured memory is stored as separate tensors instead of padded rows, unused projection rows and the unused payload probe are omitted, FP32 is used for delta solves, and the attention layer is new full MHA with RoPE. The lexical interface is 256 UTF-8 bytes rather than the retrieval campaign's 8192 entries. The old local encoder and Unified side dimensions are retained. Biases on COG modules are retained; MHA QKV and output projections are bias-free. Initialization is new. No historical weights copied.

## Configurations

`H` = Native; `U` = Native + Unified side; `A` = full causal MHA; `R` = residual GRU comparison. Proposed schedule is `HHUA` repeated (50% H, 25% U, 25% A); 75% state-based operators. This is an initial engineering hypothesis, not a measured optimum.

| Scale | Width | Layers H/U/A | Heads | FF | Parameters |
|---|---:|---|---:|---:|---:|
| 1.7M | 128 | 4/2/2 | 4 | 467 | 1700728 |
| 17M | 384 | 6/3/3 | 6 | 990 | 17003966 |
| 170M | 768 | 12/6/6 | 12 | 3005 | 169991792 |

Model uses tied embedding/head and next-byte prediction over all targets. All runs use actual allocated parameters; `config` sets the FF width to within 0.2% of the scale target. Common lexical front end intentionally retained even in all-attention/GRU arms; add ordinary lexical-only Transformer and GRU comparisons for external validity. Matched parameter counts do not imply matched active parameters or FLOPs. Full MHA has linear KV growth with context; no 256K qualification or specialized kernels. The reference decoder concatenates KV tensors; it is not a production streaming implementation.

## Engineering verification

`python preflight.py` (PyTorch 2.10.0+cpu). Actual forward/backward, future-token invariance, full vs chunked and incremental inference for each of the three sizes. `preflight_results.json` records the measurements. Very short random inputs are solely engineering tests, not model quality evidence. No GPU/long-context/speed/quantization qualification.

## Pretraining and operator search

Prerequisite: freeze legally usable document-level train/dev/test splits and source/tokenization receipts. Materialize byte streams; confirm no document overlap or test leakage. The trainer hashes input files, but file hash inequality is not proof of document disjointness. Pretraining uses dense all-target next-byte cross-entropy, not retrieval-only loss. Report bits per byte (BPB), scored bytes and wall time; never equate bytes with subword tokens.

Stage 1: 16 schedules in `train.py`, 3 paired seeds (9301, 9311, 9329), 48 planned full-budget runs. Each starts from scratch with identical sampled-data positions for a given seed and shared width/depth/parameter budget. The default 1.7M budget is 12,208 updates × 16 × 512 = 100,007,936 scored bytes per run. Evaluate validation BPB, repeated and novel key-value retrieval (including counterfactual pairs/absent-value errors), free-generation grounded QA and coherent continuation, context-length degradation, cross-session state retention, inference time and state+KV size. Do not rank before terminal runs; report all failures and all seedwise outcomes. Freeze held-out qualification before inspecting test results. Use equal-exposure comparisons and a distinct equal-FLOPs/time panel; do not claim compute equality from exposure. Tune optimizer and learning rates using the same budget per architecture, including AdamW and Muon in a separate controlled phase.

Stage 2: promote at least two Pareto candidates plus Native, Unified, full MHA and GRU controls to 17M. Proposed exposure 340M scored bytes or higher, same across arms. Stage 3: 170M after independent 17M replication, proposed 3.4B scored bytes or higher. These are budget proposals, not training receipts. Architecture scaling and training length require compute allocation. Run 1.7M/17M on appropriate GPU runners and 170M with sufficient accelerator memory; validate mixed precision before scientific runs. No automatic remote GPU submission or credential usage.

Example 1.7M run (requires actual corpora):

```
python train.py --scale 1.7m --schedule HHUAHHUA --seed 9301 --train train.bin --dev dev.bin --out runs/HHUAHHUA-9301 --steps 12208 --batch 16 --seq 512 --device cuda --bf16
```

Resumable model/optimizer/step/RNG/config/data hash checkpoint at every validation interval. Fixed validation sampling is for development only. No external benchmark result yet.
