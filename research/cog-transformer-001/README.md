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

Block size 64, eight completed recent blocks, 32 archived blocks, two archived blocks retrieved per query. Partial blocks persist across calls; only completed evicted blocks enter the archive, preserving causality. The window is block-aligned, not token-sliding. At most 576 local tokens and 128 archived tokens enter each query. At most 2,623 cached KV tokens per assisted layer after a call. FIFO eviction means tokens older than the archive cannot be exactly retrieved; the native recurrent state may encode them but is not a lossless store. Full attention is deliberately unbounded. The assisted archive consumes more state than the local-only arm. Reference gather/softmax is not an optimized sparse GPU kernel and may be slower.

## Qualification

Run from this directory:

    python test_model.py

Engineering tests use deterministic constructed inputs solely to check causality, gradients, parameter count, bounded state, restore and streaming; these are not quality datasets. Same-process restoration only. Fresh-process and BF16/GPU parity remain required.

## Real-data training

Use document-level train and validation JSONL with text strings, e.g. the existing WikiText-103 document export. Exact SHA256 deduplication and cross-split overlap rejection are built in; near-duplicate and contamination audits must be done before a research claim. Sampling is deterministic and weighted by eligible offsets, never across document boundaries. The default 100M target rounds up to a full batch. Validation draws 32 fixed batches. The default training context is now 4,096 bytes (batch two), exceeding the 2,624-byte maximum pre-eviction span. Longer-context training remains necessary for more demanding recall. No data is downloaded or bundled.

    python train.py --train /path/train.jsonl --valid /path/valid.jsonl --mode hybrid_local --seed 17 --out runs/local-17
    python train.py --train /path/train.jsonl --valid /path/valid.jsonl --mode hybrid_assisted --seed 17 --out runs/assisted-17

Run all seven arms with seeds 17, 29, 43, same hardware, precision, context, exposure and dataset hashes. Repeat with equal active training-time budgets via --time-budget, using the same target byte ceiling high enough not to bind. Active training time excludes batch sampling and evaluation and is not wall-clock. Report validation BPB and byte accuracy, throughput, prefill and teacher-forced byte decode, actual state-storage bytes, peak CUDA allocation. Profile lengths without an eligible validation document are explicitly skipped. Checkpoints contain optimizer, CPU/CUDA and sampling RNG state, source hashes, dataset hashes, hardware and elapsed training time. Atomic checkpoints and strict --resume reject incompatible settings and repair the metrics tail. Resume is from the last saved evaluation boundary, not the most recent unsaved step. Fixed validation is not an untouched final test split.

Next qualification: full real-data campaign, held-out exact answer/retrieval tasks (SQuAD/HotpotQA/MuSiQue/long-document retrieval; research-use terms verified), extended contexts, equal-compute/throughput, fresh-process state restore, optimized sparse routing kernel if useful. Do not infer 5x throughput or 95% quality from cache arithmetic.

## Second development pass

Grouped recall now computes per KV group without repeating stored keys/values across query heads; the old repeat-based path remains an oracle. This removes an avoidable temporary allocation, not the archive storage or all routing overhead. The grouped path is tested against the original forward, parameter/input gradients and token-by-token decode. No speed claim without profiling.

Pinned WikiText source: https://huggingface.co/datasets/Salesforce/wikitext/tree/00aa25585682d4957f9e86edc73f59be7419af99/wikitext-103-raw-v1 . The exporter reconstructs article boundaries from level-one headings, rejects implausible document counts, records hashes and excludes exact duplicates. Use the same export across every arm; byte counts may differ from prior exports because newline normalization is explicit. Respect dataset attribution and CC BY-SA/GFDL terms. Only receipts, not raw corpus, are published by CI.

GPU commands (on an actual CUDA host, PyTorch 2.10+):

    python -m pip install huggingface_hub pyarrow
    python prepare_wikitext.py --out /persistent/cog-wiki
    python campaign.py --data /persistent/cog-wiki --out /persistent/cog-transformer-fp32

The campaign runs a real-document one-update and streaming preflight before 21 full fits. Use separate output directories for equal-time and BF16 experiments; preflight must pass before a full campaign. Equal active time is not equal FLOPs. CPU preflight is not a substitute for GPU training. No GPU execution is implied by adding this launcher.

## Attention-only frontend gradient qualification correction

The original 4,096-byte real-data CPU job [48830816689](https://github.com/FPC-effortless/cdl-attention-experiment/actions/runs/48830816689) passed GQA and stopped in GQA+frontend. The shared parent frontend's keyhead/valhead outputs are consumed only by native H blocks; attention-only GQA+frontend had 528 unused parameters. This arm now uses parameter-free passthroughs for those two unused outputs. The original frontend embedding/residual transform and all native/hybrid paths are unchanged. Counting and matching parameters use the existing active width calculation. The focused test checks bit-exact frontend transform/restoration history with identical shared weights and finite, connected GQA+frontend gradients. Missing/nonfinite gradients are still hard failures; the real qualification diagnostic now prints their names. This is an engineering correction, not model-quality evidence.
