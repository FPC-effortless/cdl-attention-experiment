# COG-QUERY-SUPERVISION-021: independent result review

Review completed 4 December 2026, 07:00:20 UTC (08:00:20 Africa/Lagos).

## Disposition

**The 36-fit execution and its recorded outcomes are verified. The COG candidate does not meet the frozen competence criterion. The matched attention reference is substantially more accurate and faster in this bounded implementation.**

All terminal and fixed intermediate checkpoints passed inspection. An inference-only CPU replay reproduced every recorded outcome field for every fit and evaluation panel. This supports accepting the study as a complete, reproducible experimental record, including its negative result. It does not support promoting this COG configuration as a competitive attention replacement.

Only attention with 5% or 100% auxiliary contributor supervision reaches the predefined near-distribution gate in all three seeds. COG benefits substantially from contributor supervision, but neither sparse nor full contributor supervision closes its performance gap. Full-supervision COG versus plain delta remains mixed across panels and seeds.

This is a separate agent's review using the frozen model and data definitions. It is not external replication, a separately implemented architecture, or an independent rerun of training. Remote archive custody was not verified by this review and requires a separate publication/read-back record.

## Evidence and execution audit

The reviewed directory was the exact, immutable worker envelope downloaded from Kaggle version 1 of `eweewee2/cog-query-supervision-021-20261204-8f2b1caa6cd7`.

| Item | Verified result |
|---|---|
| Actual hardware | Two Tesla T4 GPUs |
| Worker runtime | Python 3.13.16; PyTorch 2.11.0+cu130 |
| Shards | Both completed, return code 0; 18 fits each |
| Scientific matrix | Four families × three supervision fractions × three seeds = 36 fits |
| Per-fit exposure | 2,700 optimizer updates; batch 32; 86,400 history presentations; 691,200 packed-record presentations |
| Total scientific exposure | 97,200 optimizer updates; 3,110,400 history presentations; 24,883,200 packed-record presentations |
| Additional engineering calibration | 128 updates per GPU, 256 total; zero additional scientific fits |
| Worker elapsed time | 1,869.73455 seconds, approximately 31.16 minutes |
| Fixed checkpoints | 36 at step 900 and 36 at step 2,700 |
| Worker file envelope | 209 manifest-listed members plus `EVIDENCE_SHA256.json` itself: 210 files |
| Source identity | All eight approved scientific source files matched in the worker envelope and local repository |

The receipt and checkpoint identities form the complete canonical matrix, with no omitted cells or substituted shorter fits. The recorded training-data digests match across model and supervision arms for each seed; label-mask digests match across model families at each supervision level; within-family initialization digests match across supervision levels; and evaluation input digests match across paired fits. Exposure is reported as presentations: paired arms reuse the same history schedules and are not independent datasets.

The two fresh CUDA calibration records passed their source, device, planned-job, batch-size, streaming and parity checks. This review independently reconstructed the shuffled shard assignments and recalculated both conservative admission estimates, including measured evaluation/checkpoint overhead, the 30% reserve and 300-second allowance. Both fit within the recorded remaining process budget.

Twice the worker elapsed interval is 3,739.46910 allocated GPU-seconds, approximately 1.039 GPU-hours, as an upper bound within that worker interval. This is not a verified provider billing or quota figure; provider startup outside the worker interval was not measured here.

## Checkpoint inspection and full CPU replay

Every checkpoint was loaded with `weights_only=True` onto CPU. All terminal optimizer state counters were exactly 2,700; all fixed intermediate counters were exactly 900. Checkpoint metadata matched the receipts, terminal checkpoint hashes matched their declared identities, model/optimizer tensors were finite, and all terminal model weights loaded strictly into the corresponding frozen model definition.

The review performed zero optimizer steps and zero training fits. It ran under Python 3.12.16, PyTorch 2.10.0+cpu and NumPy 2.5.5, with one CPU thread and deterministic algorithms. Thus outcome matching was also checked across different CPU/GPU runtimes.

| Replay quantity | Count |
|---|---:|
| Terminal checkpoints evaluated | 36 |
| Evaluation panels | 288 |
| Counterfactual families | 73,728 |
| Views / ordered-pair predictions | 368,640 |
| Individual answer positions | 737,280 |
| Fits with any outcome-field disagreement | 0 |
| Optimizer updates performed by review | 0 |

For each panel the review independently accumulated complete-family and base-only Boolean outcome arrays; individual-answer, aggregate and support counters; and input digests. Every field matched the GPU receipt exactly. This does not claim that every raw CPU logit was bitwise equal to its GPU counterpart. The worker's separate save/restore benchmark records exact continuation logits for its measurement batches, which is a narrower check.

The worker manifest was checked both before and after review, and its original bytes remained unchanged. Supporting records are [CHECKPOINT_REVIEW.json](CHECKPOINT_REVIEW.json), [CPU_REPLAY.json](CPU_REPLAY.json), [CPU_VIEW_DIAGNOSTICS.json](CPU_VIEW_DIAGNOSTICS.json) and [REVIEW_SUMMARY.json](REVIEW_SUMMARY.json).

## What the task and label fractions mean

Prefixes are packed key/value records. Queries alone are tokenized, using a small fixed vocabulary. Models receive prefix keys, prefix values and query tokens; parsed query key IDs, contributor positions and gold query-HOLD signals are not inference inputs. Held-out layouts are combinations of familiar tokens, not unknown-vocabulary tests.

The percentages below refer only to auxiliary contributor-position labels. Every arm still receives ordered-answer and aggregate-target supervision. Thus 0% does not mean unsupervised training. At 5%, exactly 4,320 histories per fit supply two contributor indices each; at 100%, all 86,400 histories do so. The sparse masks are identical across families and nested within full supervision.

A complete counterfactual family requires both ordered answers to be correct in all five views: the original question, reversed query roles, a changed queried value, a changed unrelated value and a permutation of the prefix. The strict primary metric does not require the auxiliary support or aggregate prediction to be correct. Zero complete families therefore does not mean zero correct individual answers.

The near competence gate requires at least 251/256 complete families in each of the three seeds on the eight-record familiar-pair/familiar-layout panel. Only attention at 5% and 100% passes.

## Complete accuracy matrix

Each percentage is the mean of all three seeds, each contributing 256 families. All eight panels are included. “Pairs” and “layouts” identify the respective held-out condition; “joint” holds out both.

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

### All-seed counts for the key competence and joint panels

Each triplet is the number correct out of 256, in seed order 10007, 10009, 10037. All remaining per-seed counts are retained in [INDEPENDENT_DERIVED.json](INDEPENDENT_DERIVED.json) and the full CPU replay.

| Family | Auxiliary labels | 8 seen | 8 joint | 16 joint |
|---|---:|---|---|---|
| cog | 0% | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 |
| cog | 5% | 169, 126, 113 | 134, 91, 99 | 43, 29, 14 |
| cog | 100% | 221, 214, 216 | 207, 181, 157 | 91, 72, 66 |
| delta | 0% | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 |
| delta | 5% | 138, 4, 98 | 107, 3, 83 | 27, 1, 25 |
| delta | 100% | 229, 208, 227 | 170, 180, 175 | 74, 64, 95 |
| gru | 0% | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 |
| gru | 5% | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 |
| gru | 100% | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 |
| attention | 0% | 170, 202, 186 | 35, 72, 45 | 28, 60, 25 |
| attention | 5% | 255, 256, 256 | 256, 250, 189 | 253, 239, 154 |
| attention | 100% | 256, 256, 256 | 256, 255, 255 | 256, 255, 254 |

## Scientific interpretation

**Contributor labels materially help COG in this recipe.** The near complete-family mean rises from 0% to 53.13% with 5% auxiliary labels, then to 84.77% with full labels. The gains extend to all eight recorded panels, including jointly withheld pairs/layouts at sixteen records. This establishes a useful training signal under the tested conditions, not label independence or robust task competence.

**The COG-specific advantage over plain delta is limited.** At 5%, COG is ahead in every seed on eight-record seen and joint panels. The sparse delta run at seed 10009 performs particularly poorly and contributes to the mean gap. At sixteen-record joint evaluation, one seed favors delta, and the exploratory interval spans zero. With full labels, COG and delta have mixed advantages across panels and seeds; none of the three key contrasts below provides a robust COG win. Both fail the near competence gate.

**Attention is the strongest competent comparison here.** Full-supervision attention scores 100% near and 99.61% on sixteen-record joint families. COG scores 84.77% and 29.82%, respectively. Attention at 5% already passes the near gate, but its held-pair/joint performance varies substantially across seeds; full labels improve that generalization. Its 0% arm also fails the near gate, so zero-label results alone do not establish broad architecture qualification.

**Support accuracy is insufficient evidence of correct memory use.** Full-supervision COG reaches 100% support-pair accuracy on the near base questions while achieving 97.24% individual-answer accuracy and 84.77% complete-family accuracy. The full-supervision GRU also reaches 100% base support accuracy, yet achieves only 26.68% individual-answer accuracy and zero complete families. Support is an auxiliary diagnostic with different architectural roles; it cannot replace the shared answer metric or prove the failure cause.

The following are percentage-point differences. Intervals use the frozen paired hierarchical bootstrap: resample three seeds, then base families within selected seeds, with 2,000 repeats. They preserve pairing and do not resample the five dependent views as independent cases. With only three seeds and many comparisons, they are exploratory, uncorrected intervals.

| Contrast | Panel | Mean difference (pp) | Exploratory 95% interval (pp) |
|---|---|---:|---|
| COG 5% − COG 0% | 8_test_seen | +53.12 | [+43.36, +65.24] |
| COG 5% − COG 0% | 8_test_joint | +42.19 | [+34.24, +51.70] |
| COG 5% − COG 0% | 16_test_joint | +11.20 | [+5.60, +17.06] |
| COG 100% − COG 5% | 8_test_seen | +31.64 | [+20.83, +40.89] |
| COG 100% − COG 5% | 8_test_joint | +28.78 | [+21.48, +36.33] |
| COG 100% − COG 5% | 16_test_joint | +18.62 | [+14.58, +22.79] |
| COG − delta, 5% | 8_test_seen | +21.88 | [+4.43, +46.36] |
| COG − delta, 5% | 8_test_joint | +17.06 | [+4.56, +32.81] |
| COG − delta, 5% | 16_test_joint | +4.30 | [-4.04, +11.20] |
| COG − attention, 5% | 8_test_seen | -46.74 | [-56.64, -34.24] |
| COG − attention, 5% | 8_test_joint | -48.31 | [-61.33, -35.54] |
| COG − attention, 5% | 16_test_joint | -72.92 | [-84.11, -55.47] |
| COG − delta, 100% | 8_test_seen | -1.69 | [-6.25, +3.12] |
| COG − delta, 100% | 8_test_joint | +2.60 | [-8.33, +14.33] |
| COG − delta, 100% | 16_test_joint | -0.52 | [-11.20, +8.33] |
| COG − attention, 100% | 8_test_seen | -15.23 | [-18.10, -12.50] |
| COG − attention, 100% | 8_test_joint | -28.78 | [-38.41, -19.27] |
| COG − attention, 100% | 16_test_joint | -69.79 | [-74.87, -64.06] |

All 168 architecture and supervision contrast means and confidence intervals independently reproduced the separate complete-matrix readout exactly. All 12 family/supervision cells and all 36 seeds are retained; no terminal checkpoint was selected using test performance.

## Quality and measured cost

These are the immutable T4 measurements, not new CPU latency measurements. Training wall time is the three-seed mean per fit. Inference values are means of the three seed-specific medians, each from 15 warm synchronized timing samples at eight records and batch one. The review checked positive finite raw request/prefill/query samples and independently recomputed their medians. Data generation and auxiliary support-head evaluation are outside these inference timings. These timings concern compound queries and do not measure language-model token decoding or energy.

| Family, full auxiliary labels | Total / inference-active parameters | Training wall seconds | Prefill ms | Cached query/answer ms | Whole request ms | Prefix state bytes at 8 / 16 records |
|---|---:|---:|---:|---:|---:|---:|
| cog | 24,012 / 24,012 | 137.813 | 10.61346 | 4.35929 | 15.07528 | 640 / 640 |
| delta | 24,029 / 24,029 | 106.100 | 7.46326 | 4.59254 | 12.22088 | 512 / 512 |
| gru | 23,984 / 22,400 | 45.987 | 0.43268 | 2.20198 | 2.61727 | 128 / 128 |
| attention | 23,970 / 23,970 | 44.655 | 0.55446 | 2.56352 | 3.29408 | 640 / 1280 |

At full supervision, COG uses approximately 3.09 times the training wall time and 4.58 times the warm whole-request time of attention while scoring lower. Its cached query/answer stage is approximately 1.70 times slower; its prefix stage is approximately 19.14 times slower. All supervision levels and batch-1/batch-32, eight-/sixteen-record profiles are retained in [INDEPENDENT_DERIVED.json](INDEPENDENT_DERIVED.json).

COG's prefix state remains 640 bytes per sample at sixteen records, half attention's 1,280 bytes there; at eight records both use 640 bytes. This is a real state-size tradeoff within the tested shapes, but it does not offset the observed quality and latency deficits. State backing bytes exclude model weights, intermediate activations and framework allocation overhead, and serialized state size is reported separately. No general memory-bandwidth or energy claim follows from these values.

Parameter matching uses total trainable parameters, including auxiliary heads. The GRU has 1,584 auxiliary-only parameters, giving 22,400 inference-active parameters; the other listed families use their full reported parameter count in inference. This distinction prevents presenting the GRU as exactly matched on active answering capacity.

Most COG, delta and GRU updates were gradient-clipped under the common norm-1 rule. Full-supervision attention clipped considerably less often. This is an optimization diagnostic, not evidence that clipping caused any failure. The study does not contain an optimizer, learning-rate or clipping ablation, and it does not establish that every architecture has reached its best attainable performance under tuning.

## Decision and limitations

Accept the run as a complete 36-fit experimental record with verified checkpoints and reproduced evaluation outcomes. Record a negative qualification decision for this COG configuration: it fails the frozen competence gate and is outperformed by the competent matched attention reference in both accuracy and measured request/training cost. Retain the narrower positive result that contributor supervision improves this candidate, with the limited sparse-supervision comparison against plain delta explicitly qualified.

A further mechanistic study could investigate why support localization and ordered-value answers diverge, but this result alone does not identify the cause or justify an unplanned additional training campaign. No further GPU job was launched by this review.

The scope remains a small, synthetic packed-prefix/token-query study with three seeds and one frozen optimization recipe. It provides no general-language, raw-prefix parsing, long-context scaling, COG-040 release, Mamba/BDH comparison, energy-efficiency or broad attention-replacement qualification. Continued replay fidelity is evidence integrity, not scientific novelty. Remote artifact custody and any broader research-ledger acceptance are separate decisions.

## Reproduction and identities

The review helper [review.py](review.py) reads the worker directory and writes only to a separate output directory. It imports hash-matched repository model/data definitions under `python -B`, preserving the worker's original bytecode-containing envelope. It does not create an optimizer or call a provider API.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
PYTHONDONTWRITEBYTECODE=1 \
/workspace/scratch/a350bffea894/.venv/bin/python -B \
/workspace/scratch/a350bffea894/cog021_independent_review/review.py \
--workdir /workspace/scratch/a350bffea894/cog021_parallel_output/files/cog_query_supervision_021 \
--output /workspace/scratch/a350bffea894/cog021_independent_review
```

The helper uses absolute paths for this original review environment; reproduction elsewhere must supply the same approved source tree and build receipt at equivalent configured locations. The code does not initiate training. The reference protocol is `research/cog-query-supervision-021/PROTOCOL.md` at the approved source commit.

| Identity | SHA-256 / commit |
|---|---|
| Frozen source commit | `3c6f5eacabbaddaf7434f954e768fc434deaf410` |
| Source manifest | `8f2b1caa6cd714ea25abf5fe0dd2d14c20e3648524b2404513cb94f105472d29` |
| Original worker manifest | `0f1d147d1628266606e6f54b825c730b9e42a48a085159822a635f3aed50c1ce` |
| Independent review helper | `42d74920d93944998d40957e89c8c678e6cae68965a044117f51aa2a77d4015d` |

The JSON review summary is the machine-readable completion record. Its `scientific_training_fits_performed: 0` counts work performed by the reviewer; the reviewed scientific run contains 36 completed training fits. Its `remote_archive_custody_verified_by_this_review: false` is intentional. The unused `terminal_loss_per_seed` placeholder arrays in `INDEPENDENT_DERIVED.json` contain no measurements and are not used in any finding.
