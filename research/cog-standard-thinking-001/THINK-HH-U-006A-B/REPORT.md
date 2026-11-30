# THINK-HH-U-006A–B — bank partitioning and residual-gate screen

Status: completed component study; qualification HOLD. Parent 005 archive verified against all 755 member hashes. No full NN/SS/RR/BB retraining, language retention, autonomous rule discovery, ARC evaluation, or architectural superiority claim.

## Design and results

A: 24 continuations from 005D CE and recency attention, 3 inherited seeds; 500 updates/64,000 answer targets each. B: 12 continuations from A b4, 200 updates/12,800 answer targets each. Total 36 fits, 14,400 optimizer steps and 1,689,600 target presentations. Original Delta64 is 64×16 FP32 = 4,096 B. Shared bank router and shared projected within-bank key; hard straight-through top-1, deterministic, no Gumbel noise. Four banks 16×16, eight banks 8×16, wide eight banks 16×16. Frozen-router control fixes projection weights but upstream keys remain learned. A uses a native write gain and optional gate-mass balance penalty; B crosses routing invariance on value-permuted sequences with a residual gate. The current implementation uses a dense triangular delta solve, not an optimized sparse hardware kernel. Both syntaxes are trained; third is unseen. The record and query boundaries and finite two-symbol identity alphabet remain specified, not general autonomous discovery. Parameters vary (43,857–45,393 A); same exposure rather than exact parameter/compute match. Attention is the compact recency reader, not full GQA. 24-record load is familiar identity roster only (the held roster has just 16 identities). All arms fail at least one gate. B is exploratory after A and reuses the first half of each selected A training minibatch; it does not introduce fresh training data. The attempted B held-two-record panel was stopped before new fitting because rejection sampling did not finish in the remaining finite table domain; original protocol/partial tapes retained; B replacement uses held four-record panels locked before training, familiar two-record panels retained.

### A: strict paired counts /768
| Arm | held-s0-2 | held-s0-8 | held-s1-8 | held-s0-16 | held-s1-16 | familiar-s0-24 | familiar-s1-24 | held-s2-8 | Worst trained-syntax pair accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| attention | 765 | 768 | 666 | 751 | 593 | 648 | 457 | 259 | 43.75% |
| b4 | 640 | 555 | 616 | 452 | 542 | 580 | 581 | 263 | 42.97% |
| b4bal | 661 | 609 | 571 | 484 | 477 | 553 | 563 | 288 | 48.44% |
| b8 | 653 | 578 | 476 | 466 | 373 | 531 | 532 | 263 | 35.94% |
| b8bal | 645 | 588 | 542 | 485 | 468 | 561 | 523 | 233 | 54.30% |
| b8fixed | 569 | 529 | 570 | 446 | 490 | 519 | 526 | 129 | 44.14% |
| b8wide | 583 | 551 | 525 | 447 | 468 | 553 | 548 | 202 | 44.14% |
| delta | 767 | 723 | 726 | 580 | 569 | 535 | 495 | 393 | 62.50% |


### B: strict paired counts /384 (different fresh panel)
| Arm | familiar-s0-2 | held-s0-8 | held-s1-8 | held-s0-16 | held-s1-16 | familiar-s0-24 | familiar-s1-24 | held-s2-8 | Worst trained-syntax pair accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| i0-g0 | 364 | 293 | 283 | 247 | 248 | 282 | 285 | 144 | 46.09% |
| i0-g1 | 359 | 317 | 309 | 253 | 254 | 276 | 288 | 129 | 57.81% |
| i1-g0 | 349 | 253 | 285 | 234 | 230 | 277 | 274 | 136 | 43.75% |
| i1-g1 | 344 | 291 | 282 | 247 | 220 | 270 | 278 | 137 | 50.78% |


### Selected A routing diagnostics (24 familiar, syntax s0)
| Arm | Occupied banks | Largest bank load | Query agreement with dominant record bank | Revision routing consistency |
|---|---:|---:|---:|---:|
| b4 | 3.48 | 11.45 | 56.12% | 74.86% |
| b4bal | 3.78 | 10.71 | 44.53% | 69.95% |
| b8 | 4.43 | 11.88 | 55.66% | 73.22% |
| b8bal | 7.06 | 6.25 | 38.09% | 49.73% |
| b8fixed | 6.78 | 7.08 | 39.97% | 47.27% |
| b8wide | 6.79 | 7.43 | 41.60% | 48.09% |

Dominant bank is inferred from gate-weighted writes across each owner record; it is a proxy, not exact identity assignment. Balancing increased occupied banks (4.43→7.06) but reduced query/record and revision agreement in the eight-bank arm. Increasing key dimension per bank did not qualify. B uses original native gain rather than residual-adjusted gain in route mass diagnostics.

### Oracle any-bank diagnostic, A
| Arm | held-s0-8 actual /768 | any-bank /768 | familiar-s0-24 actual /768 | any-bank /768 |
|---|---:|---:|---:|---:|
| b4 | 555 | 744 | 580 | 679 |
| b4bal | 609 | 730 | 553 | 682 |
| b8 | 578 | 740 | 531 | 660 |
| b8bal | 588 | 749 | 561 | 694 |
| b8fixed | 529 | 749 | 519 | 688 |
| b8wide | 551 | 757 | 553 | 713 |

Oracle selects a correct bank after seeing the answer; multiple candidate predictions increase chance success. This is neither an autonomous solution nor proof that each association was explicitly stored. It shows that the learned hard routing does not exploit all accessible candidate reads.

### Cost at 24 familiar records (A, mean of three per-seed medians)
| Arm | FP32 payload bytes | Process CPU ms per history + two queries |
|---|---:|---:|
| attention | 32400 | 0.3367 |
| b4 | 4096 | 0.5795 |
| b4bal | 4096 | 0.5814 |
| b8 | 4096 | 0.5962 |
| b8bal | 4096 | 0.5928 |
| b8fixed | 4096 | 0.5963 |
| b8wide | 8192 | 0.6090 |
| delta | 4096 | 0.4388 |

40 interleaved timings per seed/arm/load, batch one, one representative input at each load. Raw matrix or attention-state payload excludes parameters and bookkeeping. No GPU/serving claims.

## Verification

All 36 checkpoints and optimizer receipt hashes verified; strict reload and exact replay of 1,376,256 saved predictions; independent per-bank serial update agrees with vectorized implementation to max error 1.66893005e-06. Independent fixed-stride parser confirms 503,744 prior inputs, 96,000 new A training inputs, 192,000 labels across the three tapes, 12,288 A and 4,096 B distinct new evaluation final tables with zero overlap with earlier inputs or each other. Corrected evaluation not sealed external test; all audits same coordinator.

## Research decisions

Keep Delta64 as compact reference. Retain bank partitioning as an unqualified hypothesis, not native replacement. In A it improves some familiar 24-owner outcomes but reduces unseen-owner performance. B residual gate improves held eight-owner pairs (293→317 of 384 s0; 283→309 s1) but does not consistently improve 24. The routing invariance loss is not reliably helpful. Next: learn query-conditioned candidate-bank arbitration with top-2/read-all controls, matched compute and an independent verification loss, then pursue exact overwrite stability and qualification. No canonical promotion. Do not use oracle any-bank scores as learned results.

## Reproduction

Source archive paths relative to work/. Requires 005A–F archive extracted at /mnt/data/think005 (bank006.py refers to that absolute dependency); original parent files and A/B input tapes are included. Python, PyTorch, numpy, safetensors. Run audit006.py to independently reconstruct labels, verify prefit and checkpoint hashes, replay outputs and serial-update parity. cost006.py produces timing samples. Training scripts refuse overwrite; reproduce in a fresh copy. GATE_PROTOCOL_initial.md and gate_tapes_partial preserve stopped panel preparation, excluded from scoring. See per-seed result.json, raw prediction and routing .npz, PREFIT.json, GATE_PREFIT.json, AUDIT.json, COST.json. No credentials.
