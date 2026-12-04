# COG-QUERY-SUPERVISION-021: integration review

Reviewer: `/root/portfolio_evidence`
Review date: 4 December 2026
Final disposition: **Accept the exact bounded private submission identified below, subject to its declared live CUDA and provider gates. The data contract passes, and both requested integration guards have been corrected and reread. No scientific fit, CUDA performance, quota, or provider launch is certified by this review.**

## Frozen submission identity

The final scoped review independently parsed the frozen driver declarations, decoded the embedded payload, and compared every source member against both its manifest and the local frozen source. All eight members match. The reviewed build evidence is [BUILD_RECEIPT.json](BUILD_RECEIPT.json).

| Item | Reviewed value |
| --- | --- |
| Kernel reference | `eweewee2/cog-query-supervision-021-20261204-8f2b1caa6cd7` |
| Driver SHA-256 | `13b32751e777fe77bb8cd16ef3386eda5955db4a1a69148fad927a8830edf6c6` |
| Source manifest SHA-256 | `8f2b1caa6cd714ea25abf5fe0dd2d14c20e3648524b2404513cb94f105472d29` |
| Build receipt SHA-256 | `65275712ce9a04e8c9688630a049e6b0dda68c3db33817f084dc8e0a00c08170` |
| Privacy and network | Private; provider internet disabled |
| Resource ceiling | Two T4s; 5,400 elapsed seconds; 10,800 allocated GPU-seconds |
| Matrix | 36 distinct fit identities in two disjoint 18-fit shards |

This acceptance is specific to these bytes and resource limits. The reviewer did not submit the job. Final source hashes, the preserved prior review snapshot, and the frozen-payload verification are recorded in `DATA_AUDIT.json`. The full data audit was not rerun for documentation and analysis-only changes.

## Scope and independence

This review inspected `data.py`, `models.py`, `train.py`, `benchmark.py`, `analyze.py`, and the private-job build, worker, submission, and provider-inspection sources. The reviewer did not modify those integration sources, train a model, load a trained checkpoint, submit a job, or contact a provider.

The reviewer authored `data.py` and `test_data.py` earlier in this task. The input-derived oracle is a separate role-parsing implementation from the query renderer, and the complete exposed input tapes were checked, but this is **not an independent reimplementation of the data generator by a different author**. Review of the model, trainer, analysis, and launcher is separate from their implementation owners. Neither this agent review nor a locally passing test suite constitutes external scientific replication.

`DATA_AUDIT.json` records exact source hashes at the start and finish of the model-free audit. No reviewed file changed during that audit. Its `integration_review_refresh` records the later owner fixes, final reread hashes, and resolution status. The data source remained unchanged; the full data audit was not unnecessarily repeated. Subsequent source changes require a scoped review refresh, not reuse of the earlier hashes as if unchanged.

## Executed data checks

The full declared training tape was generated for each of seeds 10007, 10009, and 10037: 2,700 updates × 32 histories. The audit did not call a model or optimizer.

| Check | Observed result |
| --- | --- |
| Training histories across the three data seeds | 259,200 presentations; 259,200 unique actual input byte strings |
| Duplicate training inputs | 0, including comparisons across data seeds |
| Eligible histories at 5% supervision | Exactly 4,320 per fit seed; 8,640 contributor-position targets per fit |
| Training vocabulary coverage | All 27 token IDs present in every full training tape |
| Training ordered-pair coverage | All 156 admitted ordered pairs present per seed |
| Forward or reverse held-pair leakage in training | 0 |
| Actual evaluation construction | Trainer formula `fit_seed * 100000 + offset`, offsets 0, 32, …, 224; batch 32; 8 and 16 records; four test panels; five views |
| Evaluation views across all declared seeds/panels | 30,720 views; 30,720 unique input byte strings |
| Any training-seed input colliding with any evaluation-seed input | 0 |
| Input-derived oracle agreement | All 30,720 ordered-value and contributor-position outputs matched |
| Evaluation training-label masks | All disabled |
| Held-pair overlap with TRAIN, including reversal views | 0 |
| Held-layout overlap with TRAIN | 0 |
| Untrained atomic evaluation tokens | 0 |
| Query-blind complete-family possibility | 0 in every actual evaluation panel |
| Prefix-blind complete-family possibility | 0 in every actual evaluation panel |

The last two checks follow directly from required contradictory answers: base/reversed-query views share the same prefix but have distinct ordered answers; base/selected-value-change views share the same query but require a different first answer. They rule out those particular deterministic shortcuts. They do not prove the absence of every possible benchmark shortcut.

The earlier 14-test data suite passed on the same data source. Its tests cover all 240 distinct key pairs under all 16 layouts, intervention semantics, independent oracle reconstruction, input invariance to label fraction and target mutation, model RNG isolation, exact auxiliary-label counts, and input-digest reconstruction. These are engineering/data checks, not learned performance.

## Semantics and fair-comparison findings

1. **No inference target leak found in the inspected call path.** The trainer passes only `k`, `v`, and `tokens` to the model. Contributor indices enter only the selected training auxiliary loss and evaluation scoring. The oracle is confined to generator/tests/audit; it does not run in a model's answer path.
2. **The input task is explicitly bounded.** Prefix keys and values are already packed and typed. The learner decomposes one closed-vocabulary query into two ordered reads. This is not raw-prefix parsing, autonomous schema discovery, arbitrary new-alphabet generalization, a newer COG-040 language backbone, or a general reasoning demonstration.
3. **The source-specific candidate is identified.** The COG arm ports the direct-address UNIFIED-020 delta-matrix block, including its paired recurrent gates and automatic query write. The plain-delta ablation removes that recurrent branch while retaining the learned query interface. Attention is a separate comparator, not part of the COG state transition.
4. **The controls receive matched observations and training opportunities.** All four families use the same query encoder, output forms, source history tape, and auxiliary-label episode IDs. Each supervision arm starts from the same family/seed initialization. The 0%/5%/100% comparison changes auxiliary information, not examples or data exposure.
5. **Auxiliary loss strength is an explicit design choice.** A present support loss is normalized over the eligible examples and weighted by 0.5. Label sparsity is therefore not silently implemented as a 20-fold auxiliary-weight reduction. Some 5% batches naturally contain no eligible example.
6. **Parameter matching is total-parameter matching.** GRU uses 1,584 parameters in auxiliary-only support projections. Those are counted in its training parameter budget but excluded from its answer path and inference timing. Other families use native address scores. Equal total parameters do not imply equal inference-active capacity, and GRU support accuracy should not be interpreted as the same causal read mechanism as the other support measures.
7. **State sizes differ across all four controls.** The source implies 640 bytes per stream for COG, 512 for plain delta, and 128 for GRU in FP32. Attention stores 640 bytes at eight records and 1,280 at sixteen. These are logical state figures, not peak GPU memory or serialized archive sizes. Only COG and attention are state-matched at eight records.
8. **The unit of primary success is appropriate.** A family is correct only when both ordered values are exact in all five views. Aggregate answers and support accuracy remain secondary, preventing cancellation or isolated output accuracy from substituting for correct binding. The paired bootstrap resamples seed and base-family units rather than treating dependent views as independent samples. With three seeds and many exploratory comparisons, intervals do not establish a broad superiority claim.
9. **Baseline competence remains a separate acceptance requirement.** A numerical candidate lead is insufficient if the relevant matched reference fails the declared near-distribution competence floor. The 98% criterion corresponds to at least 251 complete families out of 256 in each seed. Fresh holdouts must not become an implicit tuning loop after their first evaluation.

## Runtime and evidence scope

The benchmark uses warm model-only timings for packed-prefix prefill, query encoding plus answer computation, and the complete model request. It synchronizes CUDA before/after each measurement and randomizes timing-operation order. It excludes Python data generation and auxiliary GRU support heads. It is **not language-model token decoding**, client/server latency, cold-start deployment performance, or cost per correct persistent session.

State persistence timing includes CPU state materialization/serialization and loading back to the configured device. Continuation logits are compared bit-for-bit against the same checkpoint's saved-state answer. This is a storage-path consistency check; no oracle supplies an answer in that timed path. It does not establish power-loss durability, a physical-device result, or correct learned answers. Logical state, backing storage, serialized bytes, and peak allocated GPU bytes must remain separately named. The trainer's peak GPU allocator figure spans verification/evaluation as well as the training loop; it must not be labeled training-only peak memory.

The provider driver is private and offline, requires two actual T4 devices, separates engineering calibration updates from scientific fits, refuses CPU fallback, and retains partial/interrupted outcomes. Submission code records an exclusive attempt identity before mutation, stages and rehashes the outgoing files, and refuses automatic retries. Inventory checks cover latest saved kernel versions; the code explicitly does not establish a complete inventory of interactive or older concurrent sessions. Missing saved-session HTTP 404 responses remain `NOT_FOUND`, not idle or completed sessions. Incomplete identities require a fresh zero GPU reservation in addition to adequate free quota and no conflicting observed active jobs; unexpected status errors stop admission. The source-hash target name, complete exact-name owned search, exclusive attempt, and required version-1 response guard duplication while preserving the SDK's missing/private-target ambiguity. The compact submission receipt excludes unrelated private notebook references. No live quota, available slot, launch acceptance, or GPU timing was observed by this reviewer.

## Owner corrections resolved before freeze

### R1 — Measure non-training work in CUDA budget admission

The initially inspected calibration times full-shape training updates only, then adds a fixed 300 seconds for each 18-fit shard. A full scientific fit evaluates eight panels × 256 families × five views twice, totaling **640 batched forward calls**, including sixteen-record contexts, plus checkpoint serialization and profiling. The fixed allowance does not measure that actual overhead.

Requested correction: time representative evaluation/replay/profiling/checkpoint work per family on the actual device, multiply by the number of fits assigned to that shard, and include it in the guarded whole-shard estimate. The engineering status and retained receipts should distinguish these calibration executions from scientific fits. Alternatively, explicitly describe the fixed allowance as an unverified estimate and retain a stricter admission status; do not call it measured full-shard completion cost.

**Resolved in the reviewed source.** Calibration now measures the full-sized evaluation, checkpoint write/load, restored evaluation, and profiling cycle per family. The shard estimate sums those costs for its exact family allocation, then applies `1.3 * (training + overhead) + 300`, with the separate outer save reserve retained. CPU/CUDA forward and gradient comparisons and streaming parity are also required before scientific training. The worker matches the fresh calibration to the frozen source manifest and exact shuffled shard jobs, validates finite measurement fields and engineering status, independently reconstructs the training/overhead sums, and checks the complete budget. The launch README now describes this contract. This is source acceptance; the CUDA measurements themselves have not run in this review.

### R2 — Validate evaluation receipt shape and internal arithmetic

The initially inspected analyzer checks matrix identities, exposure, digests, checkpoint bytes, and replay flags, but does not require the exact eight-panel set or validate `families`, `views_per_family`, Boolean outcome-array lengths/types, and agreement between arrays and declared counts. A truncated or internally inconsistent receipt could therefore pass these checks.

Requested correction: require the complete expected panel set, 256 families, five views, Boolean arrays of length 256, bounded integer counters and their exact denominators, and recompute complete/base counts from the arrays before the 98% gate or bootstrap. Validate relevant timing fields as finite nonnegative numbers. This is a prospective guard issue, not an accusation that any scientific result has been corrupted; none has been produced in this task at review time.

**Resolved in the reviewed source and targeted model-free fixtures.** The analyzer now requires the exact eight-panel set, fixed dimensions, Boolean array shape/type, internally consistent base/complete counts, valid dependent-view denominators, bounded integer counters, valid input digests, positive finite timing fields, and a positive integer parameter count. One valid fixture was accepted; eight invalid fixtures covering truncation, wrong Boolean type, count mismatch, an impossible complete/base relationship, denominator error, negative counter, wrong view count, and invalid digest were rejected. The tested analyzer hash and exact case names are saved in `DATA_AUDIT.json`. These fabricated validation fixtures are not model predictions or scientific evidence.

The owner also added `auxiliary_only_parameters`, `inference_active_parameters`, the total-trainable matching basis, and support-head type to fit receipts. The protocol explicitly discloses the GRU's auxiliary-only capacity difference.

### Final analysis-only strengthening

The final scoped reread confirms that scientific receipts require explicit `engineering_only: false`, explicit `replay_exact: true`, a nonempty CUDA accelerator identity, and complete update/history/packed-record/auxiliary-label exposure fields. Individual-answer counts are bounded by the actual complete/base family outcomes: the minimum is `10 * complete + 2 * (base - complete)` and the maximum is `10 * complete + 9 * (256 - complete)`. These necessary bounds correctly reject impossible summaries without claiming to reconstruct every prediction from aggregate counts.

The analyzer now also emits within-family paired supervision comparisons for 5% minus 0%, 100% minus 5%, and 100% minus 0% on every panel. These address the main dependence question directly, using the same paired seed/base-family resampling as the architecture contrasts. They remain exploratory intervals from three seeds, not multiple-comparison-adjusted universal claims. This refresh was a source review; no full data audit or neural training was repeated.

## Disposition

The generated data and inspected target-routing semantics support the declared bounded experiment. R1 and R2 are closed for the source versions identified in `DATA_AUDIT.json` under `integration_review_refresh`. **Scientific competence, GPU performance, training completion, and independent result acceptance remain unmeasured.** The live worker must still pass its hardware, parity, budget, quota, and exact-identity gates. After execution, result completeness, baseline competence, exact checkpoint custody, and independent replay remain necessary; this code review does not pre-accept their outcomes. The data audit itself applies only to the pinned data source and exact generator/evaluator schedule recorded in `DATA_AUDIT.json`.
