# COG-LM-CONTEXT-002: matched first-layer writer experiment

**Result: retain native TRI as the reference.** The contextual writer did not show a development advantage in this matched single-seed run. Do not promote it based on these results.

## What ran

Native byte-level COG-TRI and the same model with only its first-layer writer input changed to `u + 0.5*r`, using the existing recurrent context `r`. The reader, parameter count (16,996,100 each), initial tensors, optimizer, seeded examples and draw order were matched. No auxiliary head, weight transplant, new state, or separate fact reader. Both models trained on official WikiText-103 training text (28,851 retained documents) with a causal next-byte objective: seed 9301, 1,200 optimizer updates and 4,915,200 target bytes per arm. The corpus manifest matched the archived inputs, and 60 aligned official development articles were scored. The official test was not used. Training used FP32 high matmul precision on one RTX PRO 6000 Blackwell (Torch 2.11.0+cu130).

## Development results

Bits per byte (BPB), lower is better. Leading-window rows use 1,024 target bytes per article. For the last two rows, each arm predicts the same 128 target bytes per article; only the carry across the 512-byte boundary changes.

| Evaluation | Native | Contextual writer |
|---|---:|---:|
| Leading 1,024 targets/article | 1.91976 | 1.92223 |
| Final 128 targets, prefix state carried | 1.87706 | 1.87926 |
| Final 128 targets, prefix state reset | 1.87625 | 1.87878 |
| Reset minus carried on those same targets | -0.00081 | -0.00048 |

Contextual minus native: **+0.00248 BPB** (about 0.13% higher loss; contextual was lower on 29/60 articles). A 20,000-resample paired article bootstrap gives a descriptive 95% interval **[-0.00069, +0.00565]** BPB, conditional on these trained weights and this article selection. This is not a multi-seed uncertainty estimate or proof of equivalence. Reset minus carry intervals include zero in both arms. The tested prefix carry did not yield a measurable benefit on this average-loss probe; it is not a general test of memory, binding, correction or coherent generation.

The maximum streamed-versus-full logit discrepancy in this GPU high-matmul run was 0.00434 native and 0.00453 contextual. The small carry/reset effects therefore should not be treated as an exact numerical equivalence or as evidence of harmful memory. Training receipts show 526.77 and 518.27 seconds respectively, only for the two observed fit loops; no throughput claim, inference benchmark, or matched Transformer comparison was made here.

## Provenance and next decision

- [Exact code and data manifest](https://github.com/FPC-effortless/cdl-attention-experiment/tree/4220b57e751ea1d50d2a9e2bec2eedf76fd980b7/research/cog-lm-context-002-paired); parent TRI model blob `5a0602df385663a169e853847c09a1fbe16cb914`. The retrieved source byte fingerprints match the pinned GitHub blobs.
- Verified successful process exit, corpus receipt, both full optimizer traces, common initialization and draw hashes, contiguous paired evaluation records, and both checkpoint hashes against the run archive. Weights, archive access links, and per-document receipts are not in GitHub.
- Preserve the separate state-storage engineering fix. For the next model decision, retain the ordinary next-byte training path and evaluate native COG on held-out real continuations where the earlier context demonstrably changes which answer is correct, using matched cached causal Transformer and prefix-reset comparisons. Do not count an oracle or separate fact classifier as native language-model performance.
