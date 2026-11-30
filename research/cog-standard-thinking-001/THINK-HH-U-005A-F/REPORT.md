# THINK-HH-U-005A–F — learned acquisition, binding and interference diagnostics

Status: component experiments completed; qualification HOLD. No new whole HH/SS/RR/BB backbone training, language-retention test, GQA/GRU whole-model ranking, ARC score, or autonomous thinking claim.

## Scope and audit
60 fits (30 recovered A/B, 30 new C/D/control), 4,351,488 presented answer targets and 57,192 optimizer updates. Three paired seeds 5101/5107/5113. All 60 terminal checkpoint and optimizer hashes matched the saved receipts. 5,584,896 archived prediction values replayed; 9,732,096 total prediction values recounted including new corrective and isolation panels. 1,007,488 labels independently reconstructed from input tapes (not unique answers). F unchanged-path parity 27,648/27,648. Same-coordinator audits, not external replication.

## Split defect and corrective evaluation
005A verified ordered-sequence isolation but 267 of 7,168 original/counterfactual final tables overlapped training and 22 repeated evaluation tables. B had zero final-table overlap. C and D used a prior parser that failed to parse third syntax; 171 and 351 original/counterfactual evaluation tables respectively overlapped earlier-phase tables, although both were disjoint from their own actual training final tables. Keep original protocols, predictions, initial failed audit, and corrected audit; use 005E instead for cross-stage comparisons. 005E is a one-time replacement development panel (29 × 256 worlds; 14,848 original and counterfactual final tables) audited with a separate regex parser against 488,896 prior actual inputs, 442,512 unique previous final tables, and each other: zero overlap. It does not establish sealed external generalization. Training augmentation uses a known value alphabet; owner names are two-symbol strings with combinations withheld, not open-vocabulary entities. Known prefix/query boundary and synthetic grammar remain. No input parser/owner labels at regular inference.

## Corrected common evaluation
Strict paired answers out of 768 (256 shared worlds × three seeds). Original syntax s0 and held owner combinations unless stated. CF8 requires both original and counterfactual pairs correct. Min gate is worst seed/panel on 2/4/6/8 familiar/held, s0/s1; must be ≥244/256.

| Stage/arm | 2 | 4 | 6 | 8 | 12 | 16 | s1 8 | unseen s2 8 | familiar 24 | CF8 | Min gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| c_runs/delta | 764 | 758 | 721 | 704 | 630 | 553 | 670 | 346 | 521 | 676 | 221 |
| c_runs/factor_delta | 764 | 759 | 721 | 706 | 635 | 550 | 672 | 344 | 521 | 678 | 221 |
| c_runs/factor_ridge | 726 | 719 | 735 | 727 | 706 | 633 | 729 | 302 | 486 | 715 | 234 |
| c_runs/ridge | 725 | 719 | 736 | 727 | 704 | 632 | 729 | 302 | 486 | 715 | 234 |
| d_control_runs/attention | 680 | 613 | 609 | 580 | 582 | 589 | 498 | 165 | 574 | 537 | 90 |
| d_control_runs/attn_recency | 764 | 764 | 766 | 765 | 746 | 718 | 657 | 158 | 555 | 764 | 150 |
| d_runs/ce | 768 | 760 | 740 | 738 | 653 | 581 | 686 | 353 | 524 | 706 | 225 |
| d_runs/key | 767 | 758 | 735 | 733 | 657 | 575 | 689 | 338 | 512 | 704 | 229 |
| d_runs/key_gate | 767 | 759 | 734 | 731 | 658 | 574 | 689 | 332 | 513 | 705 | 228 |
| d_runs/key_gate_orth | 767 | 760 | 735 | 733 | 659 | 576 | 692 | 333 | 517 | 702 | 230 |
| ext_runs/attention | 674 | 630 | 606 | 582 | 574 | 603 | 520 | 169 | 578 | 528 | 122 |
| ext_runs/attn_recency | 763 | 767 | 768 | 768 | 762 | 731 | 680 | 200 | 571 | 768 | 143 |
| ext_runs/delta24 | 765 | 758 | 731 | 704 | 650 | 554 | 680 | 97 | 494 | 668 | 213 |
| ext_runs/delta64 | 768 | 764 | 728 | 726 | 650 | 571 | 678 | 338 | 523 | 697 | 222 |

All arms fail at least one gate. C comparison: ridge vs delta +79 pairs at 16 but -39 at 2. Tensor-product corrections negligible. D equal-exposure value-permutation training: CE-only 738/768 on held-s0-8, auxiliary penalties did not consistently improve it; attention-recency 765/768, but 657/768 at held-s1-8. Match D exposures, not FLOPs; B/C/D different continuation schedules. Attn-recency is compact retrieval, not GQA Transformer. See SUMMARY.json for all panels, per-arm failure list and conditional paired bootstrap (resamples shared worlds with trained seeds held fixed; not new-seed intervals).

## Frozen write isolation
Input-only oracle masks disable per-position gains while preserving local encoded factors, original query and token positions. Attention uses a log clamp, so zeroed gates are near-zero rather than exact removal. No solver used in normal inference. All unchanged predictions equal stored 005E results. Strict pairs across three seeds:

| Model/panel | Original | Own | Last | Drop stale | Non-target |
|---|---:|---:|---:|---:|---:|
| attn_recency / held-s0-2 | 764 | 764 | 768 | 768 | 15 |
| attn_recency / held-s0-8 | 765 | 767 | 768 | 766 | 15 |
| attn_recency / held-s0-16 | 718 | 766 | 768 | 720 | 12 |
| attn_recency / held-s1-8 | 657 | 679 | 680 | 659 | 6 |
| attn_recency / held-s2-8 | 158 | 227 | 249 | 171 | 11 |
| attn_recency / familiar-s0-24 | 555 | 768 | 768 | 555 | 8 |
| ce / held-s0-2 | 768 | 768 | 768 | 768 | 11 |
| ce / held-s0-8 | 738 | 768 | 768 | 738 | 12 |
| ce / held-s0-16 | 581 | 768 | 768 | 582 | 20 |
| ce / held-s1-8 | 686 | 768 | 768 | 686 | 9 |
| ce / held-s2-8 | 353 | 649 | 679 | 362 | 10 |
| ce / familiar-s0-24 | 524 | 768 | 768 | 528 | 11 |
| ridge / held-s0-2 | 725 | 730 | 768 | 768 | 7 |
| ridge / held-s0-8 | 727 | 748 | 768 | 768 | 22 |
| ridge / held-s0-16 | 632 | 754 | 768 | 659 | 14 |
| ridge / held-s1-8 | 729 | 735 | 768 | 765 | 7 |
| ridge / held-s2-8 | 302 | 520 | 650 | 363 | 12 |
| ridge / familiar-s0-24 | 486 | 764 | 768 | 492 | 4 |

Delta CE all target-only masks recovered all errors at 2/8/16 held original syntax and 24 familiar original syntax. 005F also finds ridge stale-write conflict: drop_stale 768/768 from 727/768 at held-s0-8. This isolates sensitivity to excluded writes/padding in a frozen implementation; it does not prove target-only masking is learned or every error has one cause. Do not include oracle scores in model rankings.

## State and runtime
At 16 records (68-byte original syntax), delta64 4,096 B, ridge64 20,480 B (Gram and RHS included), attention 22,032 B. At 24 records (100 bytes), attention 32,400 B versus fixed delta 4,096 B. At 24 records single-thread median process CPU for full acquisition + read: D CE delta 0.4490 ms, C ridge 0.4753 ms, D recency attention 0.3534 ms. One representative seed 5101; 40 interleaved timings per condition; no end-to-end serving claim, raw payload excludes tokenizer/window bookkeeping and parameters. Ridge weighted batch vs iterative Gram/RHS agrees on 384/384 argmax, max logit deviation 6.1035e-5; this is algebra parity, not measured production streaming performance.

## Next gate
Retain delta as compact reference; next investigate interference-suppressing contextual write routing, learned multiple local banks and per-owner revision competition without engineer-provided addresses. Compare equal exposures, parameters/state/cost and recency attention, across exact verified HH/SS/RR/BB when a small binding mechanism qualifies; use matched GRU/GQA controls. Keep protected query/evidence and reasoning loop separate until binding and autonomous discovery competence. Do not promote a current Standard/Thinking architecture from these synthetic screens.

## Replay
All paths relative to work/. See protocol files and source. Existing data and weights: python audit005.py; python audit_d.py. Both restore/check hashes and replay stored predictions, independently recount scores. Confirm/isolated outputs are already present; scripts refuse to overwrite; copy evidence to clean worktree and use matching pinned tapes and remove only generated outputs in that copy to rerun. CPU PyTorch and NumPy, safetensors. Original 004D archive carried as dependency; it requires earlier 003A–D for full replay.
