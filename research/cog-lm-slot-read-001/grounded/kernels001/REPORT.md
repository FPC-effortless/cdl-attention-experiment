# COG-LM-CHUNK-001: same computation, less GPU overhead

Implemented two alternatives for the existing native COG-TRI operations. The **grouped scan** computes the within-chunk prefixes in parallel over the chunk axis, then passes the small ending states in order. The **affine delta** computes each chunk's independent triangular systems for both payloads and incoming-state coefficients in one batched solve, and passes only the state recurrence from chunk to chunk. For each chunk, with `L = tril(G K K^T, -1)`, solve the unit-diagonal system `(I + L) [A, J] = G [V, K]`. The original solve is then `U = A - J S`, the new state is `S + K^T U`, and the read is `Q S + tril(Q K^T) U`. This is an algebraic rearrangement; it changes floating-point operation order, not the model equations, parameters, tokenizer, objective or checkpoint format. No persistent candidate weights were written and no long training run started.

## Actual matched timing

Exact trained 17M COG parent plus AdamW state at optimizer step 4200, batch of eight pinned real WikiText passages, RTX PRO 6000 Blackwell Server Edition, PyTorch 2.11.0+cu130. Each median uses seven synchronized full optimizer steps after three warmups. All arms use highest FP32 precision. This benchmark compares COG implementation variants, not optimized COG versus attention under a common precision and run order. These numbers exclude input staging and say nothing about inference throughput.

| Context | Reference | Grouped scan only | Affine delta only | Combined | Combined speedup |
|---|---:|---:|---:|---:|---:|
| 512 bytes | 430.35 ms | 199.02 ms | 343.66 ms | 110.44 ms | **3.90×** |
| 768 bytes | 637.81 ms | 270.20 ms | 493.80 ms | 125.54 ms | **5.08×** |

Combined peak allocated memory: 2.818 vs 2.863 GB at 512 bytes; 4.190 vs 4.197 GB at 768 (decimal GB). The main result is faster computation, not a large training-memory reduction. The isolated arms identify the grouped scan as the larger individual win. The combined arm is consistently fastest on this fixed batch; placement/order effects were not independently counterbalanced.

## What did and did not change

All nine candidate/context checks passed on CPU and all nine on CUDA at 512, 545, and 768 bytes. The 545-byte case exercises partial chunk handling. GPU max absolute differences over all candidate/context pairs: **9.54e-6 in training logits**, **3.36e-8 in gradients**, **5.97e-8 in weights after one AdamW step**, and **1.53e-5 in resumed logits**. Every GPU comparison had identical reported next-byte loss. Grouped scan alone had bit-identical training logits at each tested length. State carry was also checked. This qualifies a candidate implementation on the measured inputs, not general bitwise equivalence, multi-update stability or improved language quality.

Advance the combined implementation to a randomized multi-batch GPU check in the historical training precision, verify multi-step loss/state drift and qualify cached inference separately before making it the default. If it passes, use it as the native arm of the matched recipe and data-budget calibration under Training Standard 011, not an automatic launch of the old Whole Passages experiment.

## Reproduction and custody

- Pinned source commit: `7cc95b27262a18b925218e313fa92145495b3257`. Run `PYTHONPATH=<directory-with-the-frozen-tri_parent.py> python chunk_parity.py --wiki <pinned-train.jsonl> --parent <exact-cog-2400.pt> --device cuda --timings 7 --out RESULT.json`.
- `CPU-PARITY.json` is the valid CPU replay (batch one). The first CPU attempt is not included in the scientific comparison: its optimizer load shared mutable tensor storage between arms. The corrected script deep-copies the optimizer state, and both the final CPU run and CUDA used that script.
- `GPU-PARITY-COMPACT.json` holds all reported timing samples, parity maxima and peaks from MoLab's visible final receipt (exit 0). The first GPU process exited at import, before any profiling steps; the single retry included the candidate source directory in PYTHONPATH. No failed-run metric was pooled.
- No corpus, checkpoint or protected test material is in this package.
