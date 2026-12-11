# COG-TRANSFORMER-001

Reference implementation, not qualified model weights. Parent: ed417d59338e223e6b1c2c6a7a051743f7421bbd (STRUCTURE-004 draft); Native and optimized scalar scan reused unchanged. No change to parent files or checkpoints.

## Arms

| Mode | Composition |
|---|---|
| gqa | 12 GQA blocks, ordinary embedding |
| gqa_frontend | 12 GQA blocks with the same COG local frontend |
| native | 12 native COG blocks |
| hybrid_full | 9 native + 3 full GQA |
| hybrid_local | 9 native + 3 block-local GQA |
| hybrid_fifo | same hybrid, same bounded archive and selected block count as assisted, newest archive blocks selected |
| hybrid_assisted | same hybrid, recurrent COG-derived query selects historical blocks by normalized content score |

Attention is inserted every fourth block by default; LayerNorm/GELU and tied byte output match the parent. Each arm tunes only common FFN width to reach 17M within 0.2%. This is matched parameter count, not matched initial weights. The learned router uses the existing scalar scan, raw mean query and learned retention; archive keys are mean raw key features, while recall uses actual RoPE keys and raw values. Top-k indices are discrete; selected score priors have differentiable gradients. It is not a claim of differentiable exact selection or use of the original geometric bus for routing. FIFO uses zero score prior. Future ablation: learned router with no score prior and static score prior.

Block size 64, eight completed recent blocks, 32 archived blocks, two archived blocks retrieved per query. Partial blocks persist across calls; only completed evicted blocks enter the archive, preserving causality. The window is block-aligned, not token-sliding. At most 575 local tokens and 128 archived tokens enter each query (576 local at the last position of a block). At most 2,623 cached KV tokens per assisted layer after a call. FIFO eviction means tokens older than the archive cannot be exactly retrieved; the native recurrent state may encode them but is not a lossless store. Full attention is deliberately unbounded. The assisted archive consumes more state than the local-only arm. Reference gather/softmax is not an optimized sparse GPU kernel and may be slower.

## Qualification

Run from this directory:

    python test_model.py

Engineering tests use deterministic constructed inputs solely to check causality, gradients, parameter count, bounded state, restore and streaming; these are not quality datasets. Same-process restoration only. Fresh-process and BF16/GPU parity remain required.

## Real-data training

Use document-level train and validation JSONL with text strings, e.g. the existing WikiText-103 document export. Exact SHA256 deduplication and cross-split overlap rejection are built in; near-duplicate and contamination audits must be done before a research claim. Sampling is deterministic and weighted by eligible offsets, never across document boundaries. The default 100M target rounds up to a full batch. Validation draws 32 fixed batches. The default training context is 2,048 bytes; extended-context training is required to evaluate eviction effects. No data is downloaded or bundled.

    python train.py --train /path/train.jsonl --valid /path/valid.jsonl --mode hybrid_local --seed 17 --out runs/local-17
    python train.py --train /path/train.jsonl --valid /path/valid.jsonl --mode hybrid_assisted --seed 17 --out runs/assisted-17

Run all seven arms with seeds 17, 29, 43, same hardware, precision, context, exposure and dataset hashes. Repeat with equal active training-time budgets via --time-budget, using the same target byte ceiling high enough not to bind. Active training time excludes batch sampling and evaluation and is not wall-clock. Report validation BPB and byte accuracy, throughput, prefill and teacher-forced byte decode, actual state-storage bytes, peak CUDA allocation. Profile lengths without an eligible validation document are explicitly skipped. Checkpoints contain optimizer and RNG state but this first trainer does not implement resume. Fixed validation is not an untouched final test split.

Next qualification: full real-data campaign, held-out exact answer/retrieval tasks (SQuAD/HotpotQA/MuSiQue/long-document retrieval; research-use terms verified), extended contexts, equal-compute/throughput, fresh-process state restore, optimized sparse routing kernel if useful. Do not infer 5x throughput or 95% quality from cache arithmetic.
