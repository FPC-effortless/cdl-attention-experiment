# COG-LM-CURVE-003: longer, recoverable native-language continuation

## Locked before model updates

Start both 17M models from the exact saved Foundation-002 AdamW checkpoints (optimizer step 4,200). Use the validated grouped scan + affine delta COG implementation, the existing causal SDPA Transformer, batch 8, 768 native byte targets per sequence, FP32 tensors with CUDA matmul mode high and one paired draw. Warm up for 64 updates from half to full LR, then hold at selected LR (COG 2e-5; attention 8e-5); no end decay during this curve, so short checkpoints are not affected by premature annealing. Preserve optimizer and model at the checkpoints, not just samples.

The exact draw was reconstituted and verified on the pinned 533.5 MB WikiText training data. Its SHA-256 is b913e51dde45fd1614dae4c678ce211a083549a4d18eb416333db5177ea0fac1. Eligible windows are exact non-overlapping article byte spans: none overlaps the audited original and Foundation training spans or the conservatively reserved planned recipe-sweep/confirmation spans. This preserves unique source positions within the continuation, not unique byte strings across unrelated articles. No dev or test text trains either model.

| Updates per arm | Additional byte targets | Unique source articles in prefix |
|---|---:|---:|
| 128 (restart early) | 786,432 | 986 |
| 768 | 4,718,592 | 5,138 |
| 3,072 | 18,874,368 | 13,632 |
| 8,192 | 50,331,648 | 20,701 |

Hold out the pinned prior 60 dev articles for monitoring and report loss at additional 30/60/120/240/480/900 training-second thresholds where each arm reaches them. Equal byte exposure and equal training time remain separate comparisons. A nonfinite gradient, a greater than 0.05 dev BPB regression on either arm at a paired milestone, or the synchronized training-time limits (1,600s COG, 520s attention) stops the run. Preserve completed checkpoints and receipts, no blind restart. At observed Recipe-002 rates the full exposure projects to roughly 17 GPU training minutes for COG and 3 minutes for attention, excluding staging, validation and custody overhead. Actual performance must be measured; this is a targeted continuation and a single-seed curve, not a compute-optimality or final capability claim. Scaling across model sizes and seed replication is a separate subsequent gate.

## Generation evaluation: sealed from this run

Use official [PG-19](https://github.com/google-deepmind/pg19) real books for a fresh-domain native-generation comparison. Evaluation code and any threshold tuning must use only PG-19 validation first; no official PG-19 test content is read until the checkpoint set and evaluation recipe are locked. Do not adapt the model to PG-19 or add a reader. Use deterministic hash-selected book IDs and one scored example per eligible book, cap at 64. Within each book, select natural windows with an earlier occurrence of the genuine final word and no occurrence in the final 96-byte immediate context, using only selection rules frozen before any final-model test. Compare the original prefix, an equal-length unrelated passage with the same final 96 bytes, and those 96 bytes in isolation. Report actual greedy next-word exact match, paired change under the controls, and teacher-forced bits per target byte separately. Use an established larger frozen language model as a sensitivity check on validation before admitting the test. Check book/excerpt identity and exact 13-word overlap against verified training and previously used evaluation data; if contamination or a non-responsive validation control prevents qualification, report that and do not open TEST. This evaluates use of earlier evidence in native generation, not full factual revision.

## Research record

The protocol recomputes the draw from data and pinned replays; runner version cdaf5f887e6b1c56a2250e6efefcff0b8936bdb6, runner SHA-256 7350c80910b26e32f6c145884cd2083e2ccbd1f142de2b68db350246a81300c5. No long run or PG-19 holdout result is asserted by this document.
