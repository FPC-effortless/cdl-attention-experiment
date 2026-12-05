# COG-UNIT-002: local content routing on GPU

**Decision: do not promote learned top-1 routing as the default.** Soft two-neighbor training followed by hard one-neighbor inference was the best learned configuration on this fixture, including with near-identical tags, but it missed the predeclared near-collision gate. An exact matching intervention restored every answer without changing the trained message or readout weights. Keep the independent-unit branch separate; no changes were made to COG-CORE or NanoCOG.

Molab notebook (hosted copy in the private archive). Six fits completed on the free NVIDIA RTX PRO 6000 Blackwell Server Edition, PyTorch 2.11.0+cu130. Three seeds, two training arms, 480 updates each, 32 five-view families per update. Shutdown confirmed on the notebook dashboard.

## Strict answer score

A family is correct only when all five related views are correct. Each seed sees the same 768 families per panel. Summing across seeds counts family evaluations, not independently sampled families. Learned routes receive cue and candidate tags, not target routes or labels at inference. The exact row substitutes an equality-like rule using the same observed tags and is a deterministic diagnostic, not learned accuracy.

| Fit / inference | Unseen tags, seeds 107 / 113 / 127 | Pooled | Near collisions, seeds 107 / 113 / 127 | Pooled |
|---|---:|---:|---:|---:|
| Dense / blend both peers | 706 / 720 / 705 | 2131/2304 (92.5%) | 568 / 605 / 575 | 1748/2304 (75.9%) |
| Dense / take top one, same weights | 709 / 733 / 725 | 2167/2304 (94.1%) | 588 / 622 / 607 | 1817/2304 (78.9%) |
| Straight-through / take top one | 629 / 589 / 642 | 1860/2304 (80.7%) | 477 / 432 / 488 | 1397/2304 (60.6%) |
| Replace routing with exact match, no refit | 768 / 768 / 768 in both arms | 2304/2304 per arm | 768 / 768 / 768 in both arms | 2304/2304 per arm |

For dense-trained weights, the top-scored candidate at each hop reached the correct leaf 11,080/11,520 times on unseen tags and 9,973/11,520 times on near collisions, versus 9,968/11,520 and 8,344/11,520 for straight-through training. The predeclared gate was at least 90% strict answers and at least 95% correct physical leaf routes per seed on both panels. Neither top-one method passed it. Removing messages, removing the cue, taking the opposite candidate, or allowing only two rounds each gave zero strict families across both panels and all fits. Exact routing isolates the bottleneck to learned sender choice on this task; it does not establish real-language binding or general autonomy.

## Hardware implication

Same-weight dense versus hardened inference, per-seed median synchronized GPU wall time in milliseconds:

| Seed | Batch 1 dense / hard | Batch 64 dense / hard | Batch 256 dense / hard |
|---|---:|---:|---:|
| 107 | 0.479276 / 0.481309 | 0.587292 / 0.553159 | 0.654888 / 0.569956 |
| 113 | 0.479314 / 0.456186 | 0.631469 / 0.556971 | 0.604046 / 0.568359 |
| 127 | 0.479538 / 0.478425 | 0.595786 / 0.554170 | 0.643648 / 0.569937 |

At batch 256 the hardened path cut call time by 5.9% to 13.0% across the three seeds. At batch 1 there was no consistent gain. Both score 14 headers and update seven receivers; the hardened path runs seven rather than fourteen nonlinear payload transforms. The reference holds 960 bytes of FP32 neural state and 960 bytes of FP32 cue/tag arrays per example; this is not GPU peak memory. Timings are for this small eager implementation on one GPU, not model-wide throughput or evidence of reduced physical traffic, energy, or silicon area.

**Next experiment:** retain soft training and test a tied projection for queries and advertisements plus a margin-based two-peer fallback. Compare ranks 5 and 8 with parameter/useful-compute accounting; select any margin only on validation data. Log strict accuracy, physical routing, fraction of calls using the second peer and p50/p95 GPU latency. Keep the raw equality rule as a reference, not a neural input. Size neither a top-1-only interconnect nor dedicated silicon from this result.

Notebook raw result SHA-256: `5974a32c4d16a0fe95d62a222f9facc83b986ec6f5ae3a28738c24481149e05e`.
Embedded relay SHA-256: `2c21fecae7caa0d89f918ffdc60ed7910e7f3cb00423640d530853770022261f`.
Embedded runner SHA-256: `6b938d0cfb745dbd636d8aa3797bbdfd076ef3c7e2a3c646f93027ee4447af6b`.
The published attachment is a verified summary, not a copy of the full notebook JSON.
