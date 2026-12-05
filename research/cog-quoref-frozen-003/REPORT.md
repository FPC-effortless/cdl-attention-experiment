# COG-QUOREF-003: can frozen COG answer from a supplied real passage?

## Decision
No configuration passed the reading gate. Do not move to persistent-memory revision or W-SPU qualification on these checkpoints. Develop a competent single-snapshot evidence reader using authentic question/passage supervision before changing memory.

## Experiment

Replayed the nine 1.70M-parameter attention-free COG-JEPA-001 cores and their matching, previously trained SQuAD readouts on NVIDIA RTX PRO 6000 Blackwell. No new optimizer steps. The 2,418 human-written [Quoref](https://aclanthology.org/D19-1606/) official development questions were each read with both their author-supplied paragraph and the identical deterministic length-matched unrelated paragraph used in the prior reference. All 192-token windows were traversed without gold span placement, retrieval labels, metadata hints or supplied answer values. The readout predicts one span. Quoref hidden test was not opened.

## Official Quoref exact match and F1

Exact-match cells are counts (percentages), each out of 2,418. The F1 column uses correct context and all windows.

| Arm | Seed | Correct passage, all windows | Correct passage, first window | Unrelated passage | F1 | Correct evidence gain, pp (95% article-cluster interval) |
|---|---:|---:|---:|---:|---:|---:|
| Plain COG | 17 | 13 (0.54%) | 16 (0.66%) | 0 (0.00%) | 2.63% | 0.54 [0.20, 0.95] |
| Plain COG | 29 | 9 (0.37%) | 12 (0.50%) | 0 (0.00%) | 2.54% | 0.37 [0.14, 0.69] |
| Plain COG | 43 | 8 (0.33%) | 16 (0.66%) | 0 (0.00%) | 2.51% | 0.33 [0.08, 0.69] |
| Future-token control | 17 | 10 (0.41%) | 23 (0.95%) | 0 (0.00%) | 2.35% | 0.41 [0.16, 0.72] |
| Future-token control | 29 | 26 (1.08%) | 21 (0.87%) | 0 (0.00%) | 3.60% | 1.08 [0.61, 1.65] |
| Future-token control | 43 | 21 (0.87%) | 26 (1.08%) | 0 (0.00%) | 3.84% | 0.87 [0.49, 1.32] |
| JEPA future-latent | 17 | 15 (0.62%) | 12 (0.50%) | 0 (0.00%) | 2.66% | 0.62 [0.31, 1.02] |
| JEPA future-latent | 29 | 10 (0.41%) | 14 (0.58%) | 0 (0.00%) | 1.97% | 0.41 [0.15, 0.75] |
| JEPA future-latent | 43 | 6 (0.25%) | 10 (0.41%) | 0 (0.00%) | 1.76% | 0.25 [0.08, 0.47] |

Reading gate fixed before scoring: ≥30% exact match and ≥20 percentage points over unrelated context, in every seed for at least one training arm. The report keeps all nine paired seeds rather than ranking small differences at floor. The JSON includes the 2,410-question overlap-screened view and the single- and multi-span strata.

Prior external MiniLM answered 787/2,418 with the supplied passage and 1/2,418 with the unrelated passage. It is an answerability reference, not a parameter-, pretraining- or window-matched model comparison. This test diagnoses this COG core/readout combination; it does not resolve whether the representation, supervision or head is the limiting component. Evaluation uses supplied paragraphs and does not measure retrieval, factual revision, continued state utility, or deployment latency.

## Reproduction

See the inherited COG-GROUNDED-READER-002 PROTOCOL.md, REPLAY.md and FOLLOWUP.md. The frozen runner is the inherited followup_cog.py at commit 03d7211d2fa8f28e3f79f200655d2a049cc04f9f. Rebuild the control mapping with the pinned MiniLM tokenizer. Run the local collect_quoref.py from a sibling frozen-replay folder of the inherited benchmark, with the original artifact shape, exact dataset and previously archived COG-JEPA-001 cores/readouts. Input, runner and head hashes and final aggregate metrics are included. Raw predictions and checkpoint archives are not published.
