# COG-READER-BUILD-004: matched end-to-end evidence reader

Both 1,717,250-parameter readers completed 2,400 optimizer steps from scratch, seed 17, on one RTX PRO 6000 Blackwell. Batch size was 16. Both fit receipts record the identical draw hash and 16,997 eligible single-span training questions. No warm-start lane was run. Evaluated all 2,418 official Quoref development questions; no hidden test access.

| Reader | Exact with evidence | Official F1 | Exact with unrelated evidence | Batch-one p50 / p95 latency | Training |
|---|---:|---:|---:|---:|---:|
| Native attention-free COG | 318/2,418 (13.15%) | 17.23 | 0/2,418 | 20.91 / 23.03 ms | 260.07 s |
| Matched GQA | 460/2,418 (19.02%) | 22.80 | 0/2,418 | 5.75 / 6.83 ms | 50.44 s |

The exact-match gap, COG minus GQA, is −5.87 percentage points; 95% paired development-article bootstrap interval −9.16 to −2.48 points, conditional on this seed pair. Single-span exact was 318/2,197 vs 460/2,197. Both produced zero exact answers on 221 multi-span questions; both readers emit one span. Independent verification recomputed both metrics from saved source offsets, confirmed the complete ID sets and the two shared draw receipts, and found no identical normalized training paragraphs or titles in development. This does not rule out paraphrases or nonexact overlap.

Neither arm passed the predeclared 30% exact / +20 point evidence gap gate. COG reached 69.1% of matched GQA exact accuracy and its measured p50 latency was 3.64× longer. These are equal-update results, not an equal-GPU-time comparison. Timing includes tokenization, windowing and span extraction; it excludes broad application overhead. No production speed or memory advantage is established. Both models re-read supplied evidence; results establish evidence use for this task, not coherent free generation, durable state, or a particular binding failure.

Keep the COG build as a runnable reference, not a competitive checkpoint. The next model-building change should improve the common training setup first, such as applying the same real-text pretraining budget to both backbones before fine-tuning, then repeat the same competence check. Keep the native architecture and defer new memory mechanisms until that comparison gives a qualified reading reference. Maintain the separate causal generation and memory acceptance gates.

## Reproduce and verify
Use the pinned source and inputs from commit `4c520181c996654c93ae7c9513de8fe0f5fe2aba`, following README.md. The verified private source archive from the GPU was SHA-256 `7f90e667190281684858982f1af4dbe4d78329f6146a72d4289206ee1e45e8cc`. Run `python verify_results.py quoref.zip MISMATCH.json COG-READER-BUILD-004-fits.zip verification` with the published scoring code. This checks both checkpoint schemas and all output offsets, recomputes metrics, screens exact source overlap and calculates the paired interval. It does not retrain the models.
