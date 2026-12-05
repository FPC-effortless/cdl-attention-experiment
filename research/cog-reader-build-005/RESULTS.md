# COG-READER-BUILD-005: shared causal warm-up improves both readers

Four completed GPU phases on the same RTX PRO 6000 Blackwell, seed 17: 2,400 next-token pretraining updates per architecture (6,144,000 targets per arm), then 2,400 fine-tuning updates per reader. Both readers have 1,717,250 parameters and used the same draws, tokenizer, and QA budget as BUILD-004. The two causal cores each have 1,698,528 parameters. The added phase changes total compute versus BUILD-004; comparisons are equal in exposures and optimizer updates across architectures, not wall-clock training.

| Reader | BUILD-004 exact | BUILD-005 exact | BUILD-005 official F1 | Unrelated evidence exact | BUILD-005 p50 / p95 latency |
|---|---:|---:|---:|---:|---:|
| Native COG | 318/2418 (13.15%) | 593/2418 (24.52%) | 27.67 | 0/2418 | 20.53 / 22.90 ms |
| Matched GQA | 460/2418 (19.02%) | 643/2418 (26.59%) | 29.76 | 0/2418 | 5.81 / 6.80 ms |

COG's exact-match deficit narrowed from 5.87 to 2.07 percentage points. The paired article-resampling 95% interval for the final COG-minus-GQA gap is [-4.82, +0.69] points, conditional on this seed pair; this neither establishes parity nor an advantage. COG reached 92.2% of GQA's point estimate and took 3.53 times as long on median single-request latency (questions with supplied evidence; tokenization/windowing/extraction included; no generation). COG training took 232.14 s + 242.38 s vs. 45.78 s + 48.55 s for GQA, excluding intake/evaluation.

Sensitivity: excluding all 102 DEV questions in four articles sharing a normalized 32-word span with any original supervised training passage, COG improved 306/2316 → 556/2316 (24.01%) and GQA 433/2316 → 617/2316 (26.64%). COG reached 90.1% of the matched GQA score on that subset. Pretraining removed overlapping source passages; QA recipes were not changed. The filter does not exclude paraphrase contamination.

Both models passed the 20-point correct-versus-unrelated gap, but missed the 30% absolute exact-match promotion gate. COG also missed 95% relative exact. The reader still emits one span, and neither model solved any of the 221 multi-span questions exactly. Both reread supplied evidence; this is not evidence about memory carry or coherent generation. The retained weights are development checkpoints, not competitive qualification. Do not start memory edits or treat this as a reason to modify W-SPU. Before promoting, use an equal-total-training-compute control, stronger shared training on article-disjoint data with multi-span output, additional seeds, and a final independent benchmark.

Independent replay verified the original archive hash, all four finite checkpoint files, paired draw receipts, per-arm pretrain-to-QA checkpoint hashes and source offsets and metrics for every DEV question, with and without relevant context. See `verify.py`. Raw evidence and checkpoints are private.
