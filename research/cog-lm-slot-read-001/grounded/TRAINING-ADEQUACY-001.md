# COG-LM-TRAINING-ADEQUACY-001

This audit applies [COG-TRAINING-STANDARD-011](https://github.com/FPC-effortless/woyengi-research-evidence/blob/39c7a698c0f15035df4cf2f01c6d0b7c714e19f9/research/COG-GEO-MULTIRATE-003/TRAINING_ADEQUACY_CORRECTION_011.md) to the exact 17M byte-language models, not the separate 1.087M study. No new neural training, architecture change or test-set access.

## What the models actually saw

| Matched exposure per model | Target presentations | Distinct target positions | Documents |
|---|---:|---:|---:|
| Original TRI | 4,915,200 | 4,896,486 | 7,505 |
| Foundation-001 | 7,372,800 | 7,309,303 | 10,079 |
| Foundation-002 | 9,830,400 | 9,737,573 | 12,245 |
| Full completed lineage | 22,118,400 | 21,656,958 | 18,864 |
| If Whole Passages were added (not run) | 30,965,760 | 29,816,580 | 21,415 |

The completed lineage covered **4.06%** of the 533,514,588 admitted WikiText bytes. **2.09%** of completed target presentations repeated an already counted position. The planned extension adds 8,847,360 presentations but only **8,159,622** positions not previously targeted. Its DWIE windows repeat about **27.5%** of target presentations within the stage. There were zero byte-identical whole records inside either admitted source.

At approximately 17M parameters the completed lineage represents **1.30 byte targets per parameter** or roughly **0.28 GPT-2 reference tokens per parameter**. This does not prescribe a minimum or a compute-optimal ratio. The key evidence for an adequacy audit is sparse corpus coverage and continued held-out improvement in both models.

A position means an article ID and byte offset, not a new textual string or a deduplicated fact. Distinct windows can overlap. The audit merges their supervised target intervals (excluding the first conditioning byte), verifies the pinned SHA-256 digests and discloses exact full-record duplicates separately. It does not certify absence of near duplicates or detect repeated phrases across articles. The original 1,200 optimizer updates are part of the model's lineage, but not the later 4,200-step AdamW counter: FOUNDATION-001 initialized a fresh optimizer.

On a deterministic random sample of 2,048 admitted WikiText documents (38,542,703 UTF-8 text bytes), the pinned GPT-2 tokenizer produced 8,413,583 tokens: **4.581 bytes per reference token** (article-bootstrap interval 4.567–4.595). On all 591 admitted DWIE training documents the ratio was **4.881**. This is a reference conversion, not a claim that these byte models trained on BPE tokens. Ratios on sampled full documents do not exactly tokenize the sampled training fragments. The WikiText and DWIE record hashes are in the data ledger. The staged run's development panel was neither changed nor opened by this audit.

## Timing and operations are not the same metric

The final 800-update Foundation-002 segments recorded **365.034 s COG** and **20.966 s cached-Transformer model** on the reported RTX PRO 6000, about 456 ms vs 26 ms per update. This is training-loop time in the reference implementations; attention is causal SDPA during training, not decoding with the KV cache. Timings include input/tensor work and periodic serialization, exclude the subsequent development evaluation, and do not establish an intrinsic architecture speed ratio. Earlier COG timing receipts have gaps after resumes, so summing them does not give its total training time. Over those last 800 updates development loss kept falling, from **1.70305 to 1.68540** for COG and **1.72958 to 1.71184** for attention. Both slopes remain nonzero over the observed segment; these curves alone cannot establish convergence or scaling laws.

The operation ledger counts dense linear products, tied logits, native delta batched matrix products, and causal versus square attention arithmetic separately for batch 8 at 512 and 768 bytes. At 512, that gives about **139.22 billion counted forward FLOPs for COG** and **158.36 billion for attention** under the ideal triangular-count convention. These counts exclude the scan, solve, normalization, softmax, backward, optimizer and kernel overhead. They are not measured GPU FLOPs. That the implementation with fewer counted forward multiply-adds took longer is precisely why we should profile both instead of using a common 6ND estimate or pretending equal updates mean equal compute.

## What to run next

1. **Profile first, don't promote or discard either model.** Use the paired real-batch CUDA profiler on the existing RTX PRO 6000. Use the same inputs at 512 and 768 bytes, verify exact parent digests, report elapsed time after GPU synchronization, peak allocations and per-operator FLOP coverage. Trace forward, backward and optimizer separately; review the native scan and triangular solve costs and SDPA kernel selection. This is a disposable engineering profile, not the whole-passage run. No mutated checkpoints are retained.
2. **Pick a fresh real-text training budget before comparing architectures.** Audit and freeze deduplicated train/dev/test splits; report distinct coverage, bytes, reference tokens, and repeat exposure. Hold the independent language and correction panels sealed. On the development split, calibrate learning rate and global batch for each architecture using equal tuning compute and the same pinned data ordering. Use a shared warmup/stable schedule plus short decay forks to compare budgets without confounding checkpoint age with the final learning rate.
3. **Measure a learning curve, then select the substantive budget.** At the existing 17M width, use the measured training rate to choose at least three declared byte-exposure checkpoints on a common run; add another model width at overlapping actual compute budgets before fitting a scaling trend. Reserve distinct continuations for iso-data and iso-compute comparisons, then measure GPU decode and state size at matched quality. Judge memory utility with native generation and long-context evidence swaps after competent baselines exist. No fact-specific reader, changed evaluation panel or synthetic fallback.

The frozen 1,440-step run is an exploratory development candidate, not a final model comparison. It remains unlaunched. Do not auto-launch it on upload; verify the measured compute/data/recipe budget first.

## Replay

Run in this directory with CPython, NumPy 2.3.5, tokenizers 0.21.4 and PyTorch 2.10. Supply the fingerprinted train-only inputs (not bundled).

```sh
python training_exposure_audit.py --wiki /path/train.jsonl --dwie /path/whole-passages-dwie-train.jsonl \
  --manifest /path/whole-passages-manifest.json --tokenizer /path/gpt2/tokenizer.json --out replay.json
python profile_training_step.py --static --out static.json
# Engineering profile on authorized CUDA only. Requires exact {cog,attention}-2400.pt.
python profile_training_step.py --wiki /path/train.jsonl --parents /path/parents --out gpu-profile.json
```

The profile command is prepared, not yet run on CUDA. It records real-batch wall time and profiler operator coverage; uncounted ops are visible rather than silently assumed to cost zero. No training campaign was launched by this audit.
