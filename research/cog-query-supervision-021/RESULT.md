# COG-QUERY-SUPERVISION-021: result and interpretation

4 December 2026. **Complete experiment; COG qualification failed.**

The 36-fit matrix completed on two Tesla T4 GPUs. Independent checkpoint inspection and full CPU inference replay reproduced every recorded outcome field. The resulting evidence supports a negative qualification decision for this COG configuration: it fails the frozen competence criterion, while matched attention with 5% or 100% auxiliary contributor supervision passes. Attention is also faster in the recorded implementation.

The narrower positive result is that contributor supervision substantially improves COG. Its improvement does not establish an architectural advantage over the strongest matched reference, and full-supervision comparisons with plain delta remain mixed. See the [independent review](evidence/final-review/INDEPENDENT_RESULT_REVIEW.md), [complete generated results](RESULTS.md), [machine-readable summary](SUMMARY.json) and [all cost measurements](MEASUREMENTS.csv).

## Scope and metric

This is a controlled continuation of UNIFIED-020: packed key/value prefixes and tokenized compound queries, approximately 24,000 trainable parameters, three paired seeds, and one frozen optimization recipe. It is not a raw-prefix language-model experiment. The held-out query layouts combine familiar tokens; no token is unknown at test time. The [prospective protocol](PROTOCOL.md) defines the matrix and decisions.

Each fit received 2,700 updates at batch 32: 86,400 history presentations and 691,200 packed-record presentations. Across 36 fits this is 97,200 updates and 3,110,400 history presentations. Paired arms share history schedules; these totals are presentations, not independent datasets. The 256 admission-calibration updates are engineering work and add no scientific fits.

The percentages below are **auxiliary contributor-label fractions**. Every condition receives ordered-answer and aggregate supervision. The 5% arm supplies exactly 4,320 labeled histories, or 8,640 contributor indices, per fit. The 0% arm therefore means no contributor labels, not no answer supervision.

A complete family requires both ordered values to be correct in all five views: base, reversed query roles, changed queried value, changed unrelated value and permuted prefix order. Every seed contributes 256 families to every panel. This strict measure tests consistent behavior under interventions; zero complete families does not mean zero correct individual answers. The near competence gate requires at least **251/256 families in every seed** on the eight-record familiar-pair/familiar-layout panel.

## All 12 accuracy conditions

Entries are three-seed mean percentages of complete families. “Pairs” and “layouts” refer to the corresponding held-out condition; “joint” withholds both. Every seed and panel is retained in [RESULTS.md](RESULTS.md) and [SUMMARY.json](SUMMARY.json).

| Family | Auxiliary labels | 8 seen | 8 pairs | 8 layouts | 8 joint | 16 seen | 16 pairs | 16 layouts | 16 joint | Near gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| cog | 0% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | FAIL |
| cog | 5% | 53.12% | 42.58% | 53.52% | 42.19% | 16.02% | 11.98% | 19.53% | 11.20% | FAIL |
| cog | 100% | 84.77% | 72.92% | 84.38% | 70.96% | 46.35% | 28.39% | 41.41% | 29.82% | FAIL |
| delta | 0% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | FAIL |
| delta | 5% | 31.25% | 27.47% | 32.94% | 25.13% | 9.38% | 7.42% | 8.85% | 6.90% | FAIL |
| delta | 100% | 86.46% | 68.10% | 85.29% | 68.36% | 42.84% | 26.04% | 42.97% | 30.34% | FAIL |
| gru | 0% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | FAIL |
| gru | 5% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | FAIL |
| gru | 100% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | FAIL |
| attention | 0% | 72.66% | 18.23% | 68.49% | 19.79% | 60.55% | 18.75% | 58.59% | 14.71% | FAIL |
| attention | 5% | 99.87% | 89.06% | 100.00% | 90.49% | 100.00% | 86.46% | 99.74% | 84.11% | PASS |
| attention | 100% | 100.00% | 99.87% | 100.00% | 99.74% | 100.00% | 99.87% | 100.00% | 99.61% | PASS |

COG improves from 0% to 53.125% near accuracy with 5% contributor labels, then to 84.77% with full labels. Its full-label sixteen-record joint accuracy is 29.82%, compared with attention's 99.61%.

Generalization remains seed-sensitive. Attention's 5% sixteen-record joint counts are **253, 239 and 154 out of 256**; its mean of 84.11% hides substantial variation. Full labels raise those counts to 256, 255 and 254. COG's corresponding full-label counts are 91, 72 and 66. All triplets use seed order 10007, 10009, 10037.

COG at 5% beats delta in every seed on the eight-record seen and joint panels, but the sixteen-record joint advantage is mixed: +4.30 percentage points, with an exploratory 95% paired interval of −4.04 to +11.20. At full supervision, COG minus delta is −1.69 points near, +2.60 points on eight-record joint, and −0.52 points on sixteen-record joint; all three intervals cross zero. These references fail competence, so those numerical differences do not establish qualification. The paired intervals resample seeds and base families, retain dependent views together, and are exploratory given three seeds and multiple comparisons.

Auxiliary support accuracy does not establish correct ordered retrieval. Full-label COG has 100% near base support-pair accuracy, 97.24% individual-answer accuracy and 84.77% complete-family accuracy. Full-label GRU has 100% support-pair accuracy but 26.68% individual-answer accuracy and zero complete families. The GRU support probe is auxiliary to its answering path; support accuracy cannot serve as the shared architectural ranking metric.

## Full-supervision cost

Training wall time is the three-seed mean per fit. Warm inference timings are means of seed-specific medians, each from 15 synchronized T4 samples, at eight records and batch one. Data generation and auxiliary support-head evaluation are excluded from these inference timings. These are compound-query measurements, not token-decoding rates or energy measurements.

| Family | Total / inference-active parameters | Training wall seconds | Prefill ms | Cached query/answer ms | Whole request ms | Prefix state backing bytes, 8 / 16 records |
|---|---:|---:|---:|---:|---:|---:|
| cog | 24,012 / 24,012 | 137.813 | 10.61346 | 4.35929 | 15.07528 | 640 / 640 |
| delta | 24,029 / 24,029 | 106.100 | 7.46326 | 4.59254 | 12.22088 | 512 / 512 |
| gru | 23,984 / 22,400 | 45.987 | 0.43268 | 2.20198 | 2.61727 | 128 / 128 |
| attention | 23,970 / 23,970 | 44.655 | 0.55446 | 2.56352 | 3.29408 | 640 / 1280 |

COG takes approximately **3.09× the training wall time** and **4.58× the whole-request time** of full-label attention, with lower accuracy. Its sixteen-record prefix state is half attention's size, but that saving does not establish overall efficiency. Prefix state bytes exclude weights, intermediate activations and framework overhead. Parameter matching uses total trainable parameters; GRU's 1,584 auxiliary-only parameters explain its lower inference-active count. All label fractions, batch sizes, record lengths, state serialization and restoration measurements remain in [MEASUREMENTS.csv](MEASUREMENTS.csv).

## Proposed causal diagnostics

These are proposals for a separately specified follow-up, not results of this experiment:

1. **Separate query interpretation from value recovery.** Measure ordered key/role decoding on the frozen query representations, then apply controlled oracle-contributor interventions to the COG/delta read paths. Compare changes on the same five views to test where localization and value retrieval diverge.
2. **Test the automatic query write.** Compare the frozen COG read with a controlled intervention that preserves the prefix state during query processing. Predeclare the comparison and inspect both answer changes and state changes before attributing failure to overwriting or interference.
3. **Test optimization sensitivity under matched budgets.** Predeclare a validation-based learning-rate/clipping study across COG, delta and attention, with fresh held-out evaluation. Most COG/delta/GRU updates were clipped in this run, but clipping frequency alone does not show that clipping caused their failures.

No additional training was launched for this result review. The present evidence does not identify a single failure cause or establish each architecture's best achievable tuned performance.

## Verification and custody

The [review completion record](evidence/final-review/REVIEW_SUMMARY.json) verifies 36 terminal and 36 step-900 checkpoints. Full CPU replay covers 288 panels, 73,728 families and 368,640 ordered-pair predictions, with **zero outcome-field differences**. The reviewer performed no optimizer updates. The exact original worker envelope remained unchanged. The [review helper](evidence/final-review/review.py), [checkpoint inspection](evidence/final-review/CHECKPOINT_REVIEW.json), [full CPU replay](evidence/final-review/CPU_REPLAY.json) and [independently derived tables](evidence/final-review/INDEPENDENT_DERIVED.json) preserve the audit trail.

This is independent agent validation using the frozen definitions, not external replication or a separate architecture implementation. The 1,869.73455-second worker interval does not establish provider billing or total startup-inclusive quota consumption.

**Remote custody is verified.** The [remote custody receipt](evidence/REMOTE_CUSTODY.json) records unauthenticated readback of the exact public GitHub manifest and all 27 parts at immutable commit `732111ab66584b111db2f5ee5028b5db2ec6ee3d`, completed at 07:09:54 UTC on 4 December 2026. Every part's size, SHA-256 and Git blob identity passed. Reassembly produced the original 27,503,006-byte ZIP, SHA-256 `ad322ec2abc9d01f08f5a1153456684406bfaf622d659b93e12beb02f53396d1`; ZIP CRC, exact 214-member coverage and every member's size and SHA-256 passed. The original [archive manifest](evidence/checkpoint-parts/MANIFEST.json) remains unchanged and describes local verification at creation time; the later receipt establishes remote custody. See the [archive instructions](evidence/checkpoint-parts/README.md) to retrieve and reconstruct it.

The appropriate disposition is to retain a complete, reproducible negative qualification result, with contributor-supervision gains recorded at their measured scope. This study grants no COG-040 release, general-language, raw-prefix parsing, long-context, Mamba/BDH, energy-efficiency or broad attention-replacement promotion.
