# COG-EQUAL-TIME-001: measured quality at a fixed training-time budget

## Correction and measured conclusion

The earlier matched-exposure result did not justify an architecture recommendation at equal compute. Learning per example and learning per hardware second are different empirical questions: a faster model can consume more training examples within the same time budget. Neither a parameter count nor a short throughput measurement resolves the resulting learning curve.

A separate prospective five-arm, three-seed, fresh-start pilot has now completed. Its protocol and actual trainer were committed before GPU execution. Every fit received 60 synchronized training-loop wall seconds under a common time-based learning-rate schedule, with full development evaluation at initialization and the 15/30/60-second boundaries. This report includes all 15 fits; no fit failed or was discarded.

**For this implementation, device, recipe and 60-second budget, A0 achieved the lowest observed development loss and processed about 10.7 times as many target-byte presentations as native COG. Walsh had roughly native throughput and higher development loss. These observations do not select or reject an architecture generally, establish optimized-kernel potential, or establish intelligence retention.**

The original matched-exposure screen and the new timed pilot use different schedules and batch/context sizes. Their rankings cannot be compared as a causally isolated demonstration of a ranking reversal. The earlier 36-fit, 64-step GPU panel also remains a separate, incomplete prefix of its 3,072-step schedule. This new 60-second pilot is complete for its own declared horizon.

## Results at the 60-second boundary

Loss is full-validation bits per byte (BPB), lower is better. The uncertainty shown here is sample standard deviation across the three independent training seeds, not a confidence interval. Update and exposure columns are means across seeds. Training stops after the update crossing the time boundary, so actual time includes a small measured overshoot.

| Architecture | Stored parameters | Validation BPB, mean ± SD | Updates, mean | Target presentations, mean (M) | Actual training seconds, mean | Pooled targets/s relative to native |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native COG HH | 1,077,504 | 3.04203 ± 0.03845 | 337.67 | 11.065 | 60.119 | 1.000× |
| COG-Walsh | 277,926 | 3.43849 ± 0.03170 | 335.00 | 10.977 | 60.076 | 0.993× |
| COG-Band | 277,926 | 3.40070 ± 0.03567 | 333.67 | 10.934 | 60.077 | 0.989× |
| COG-Dense-Small | 277,704 | 3.45882 ± 0.03837 | 336.33 | 11.021 | 60.103 | 0.996× |
| Transformer A0 | 1,077,024 | 2.05191 ± 0.01621 | 3610.00 | 118.292 | 60.006 | 10.711× |

Throughput is `sum(target presentations) / sum(actual training seconds)` within each arm, divided by the native value. These are randomly sampled, potentially overlapping target-byte presentations, not distinct bytes or complete corpus passes. Parameter totals include stored inactive edge taps and inherited probes; they are not a FLOP measure.

![Observed equal-time learning and exposure curves](evidence/gpu_equal_time.png)

The figure shows all three post-training observations, mean ± sample SD and faint individual-seed points. Lines connect observations; they do not estimate losses between checkpoints or beyond 60 seconds. Initialization scores are preserved in the detailed report and raw evidence.

## What the trajectories support

| Architecture | 15 s mean BPB | 30 s mean BPB | 60 s mean BPB |
| --- | ---: | ---: | ---: |
| Native COG HH | 4.25443 | 3.40762 | 3.04203 |
| COG-Walsh | 4.49201 | 3.77597 | 3.43849 |
| COG-Band | 4.48816 | 3.72718 | 3.40070 |
| COG-Dense-Small | 4.52825 | 3.80154 | 3.45882 |
| Transformer A0 | 2.47537 | 2.18138 | 2.05191 |

Walsh's measured throughput relative to native is 0.992822× despite its 74.2% reduction in stored parameters. It therefore did not obtain a larger exposure budget in this eager implementation. Its observed mean BPB deficit versus native is 0.237587 at 15 seconds, 0.368348 at 30 seconds and 0.396458 at 60 seconds. The descriptive interval for the paired 60-minus-15-second gap change is [−0.000927, +0.318669], so the observed widening should not be promoted into an established long-term trend.

A0 processes a mean 118.292 million target-byte presentations versus native's 11.065 million. Its loss is lower at all three post-training time boundaries. Its mean advantage over native narrows from 1.779059 BPB at 15 seconds to 0.990121 BPB at 60 seconds. No crossover time was measured; A0 already led at the first 15-second checkpoint. There is no basis for extrapolating either a permanent advantage or a later catch-up time.

### Paired endpoint contrasts

Each seed is compared with the same seed in the reference arm. Negative differences favor the candidate. Intervals use a descriptive paired t interval with two degrees of freedom. Three seeds, multiple comparisons, one device and one corpus limit inference; these intervals are not a preregistered architecture-promotion rule.

| Contrast at 60 s | Mean BPB difference | Descriptive paired 95% t interval |
| --- | ---: | ---: |
| COG-Walsh minus Native COG HH | +0.396458 | [+0.249314, +0.543603] |
| COG-Walsh minus COG-Band | +0.037786 | [-0.034290, +0.109862] |
| COG-Walsh minus COG-Dense-Small | -0.020333 | [-0.110326, +0.069661] |
| Transformer A0 minus Native COG HH | -0.990121 | [-1.074230, -0.906011] |

The Walsh–Band interval spans zero. This pilot does not demonstrate a Walsh-specific benefit; it also does not establish equivalence or general Band superiority. The dense control is similarly inconclusive for isolating a Walsh-specific gain. The band-only control remains essential in subsequent budgets and implementation changes.

For the predeclared 3.0 and 2.8 BPB thresholds, every A0 seed qualifies at the first 15-second observation. Every COG seed remains above both thresholds at the observed endpoints through 60 seconds. The raw analysis reports observation brackets and right-censoring. It does not interpolate a first crossing, exclude a transient unobserved crossing, or invent a finite time-to-quality speedup for a censored arm.

## Experimental controls and accounting

- Five original primary architectures, seeds 17/29/43, fresh model and optimizer state for each fit. No 64-step checkpoints were resumed.
- Same pinned WikiText-103 train/validation byte encoding. Every evaluation scores all 1,148,007 validation targets. TEST is not retrieved or scored.
- Same batch 32, context 1,024, FP32, AdamW peak learning rate 0.0003, betas (0.9, 0.95), weight decay 0.1 and gradient clip 1.0.
- Same schedule indexed by accumulated training time at the start of each update: 6-second warmup, then cosine decay through the fixed 60-second horizon. The 15- and 30-second observations do not restart or shorten that schedule.
- Two disposable, full-shape optimizer warmup updates per fit; model, optimizer, sampler and CPU/CUDA RNG state are restored before timed training. Their actual cost is separately recorded.
- Seed-specific PCG64 sample streams. Faster arms consume longer prefixes. Saved sample arrays and common minimum prefixes are verified; terminal sample hashes are not incorrectly required to match when exposures differ.
- Serial runs on the same NVIDIA RTX PRO 6000 Blackwell Server Edition, recorded UUID and driver, PyTorch 2.11.0+cu130, CUDA 13.0, NumPy 2.4.6, Python 3.13.11, two Torch threads, deterministic algorithms and TF32 disabled.
- Frozen run order has mean position 3 for every arm: seed17 native/Walsh/Band/dense/A0; seed29 A0/Walsh/dense/native/Band; seed43 Band/dense/A0/native/Walsh. This balances mean order, not all possible order or carry-over effects.
- The timer includes sampler draws, gathering and transfer, forward/loss checks, backward, clipping, optimizer work and CUDA synchronization. Validation, logging, setup and checkpoint/export work are outside the training clock.
- Every time boundary is crossed by at most one complete update. Maximum observed overshoot is 0.163228 seconds. No update cap, divergence, failed fit or changed schedule was used to truncate or replace an observation.

The panel contains **14,858 timed updates and 486,866,944 target-byte presentations**. Summed synchronized training time is **901.140724 seconds**. The following phase totals come directly from the saved receipts:

| Recorded phase across 15 fits | Seconds |
| --- | ---: |
| Timed training | 901.140724 |
| Per-fit setup | 6.119003 |
| Disposable warmup | 4.571616 |
| Development evaluation | 60.626819 |
| Checkpoint creation | 1.589346 |
| Logging | 13.722202 |
| Summed per-fit local end-to-end calls | 996.541713 |
| Initial notebook bootstrap and admission | 21.522517 |
| Post-training full-validation replay | 47.751936 |

The end-to-end row includes the per-fit phases above plus residual local overhead; it is not additive with those rows. Its recorded scope is local calls through checkpoint creation, excluding external persistence callbacks and idle pauses. Bootstrap and replay occur separately. Archive export/download and provider allocation are not fully timed here. These measurements therefore establish an equal-training-wall-time comparison, not equal FLOPs, energy, billed allocation or total lifecycle cost. The one instantaneous device-power observation is not an energy measurement.

## Verification and preserved artifacts

All 45 endpoint model snapshots were loaded into fresh matching models in the same GPU session and evaluated again on the complete validation stream. **45/45 reproduced BPB exactly, with maximum absolute difference 0.0.** This checks checkpoint inference consistency; it is not independent training replication.

The actual 204,488,569-byte checkpoint export was downloaded, and its byte count and SHA-256 were checked against the visible GPU export receipt. A separate CPU verifier then passed all 15 inner bundles, 45 model snapshots, 15 terminal optimizer/RNG recovery states, and all 14,858 update records. It independently recomputed timing sums and learning rates, checked every actual sample plan and common prefix, verified frozen source/corpus identities, checked restricted-loaded tensor structure/finiteness and AdamW coverage, and cross-checked the GPU replay records. This CPU audit does not itself replay GPU inference or reproduce training.

The archive contains 15 per-fit ZIPs, the exact GPU evidence JSON and a README. Each fit retains model snapshots at 15/30/60 seconds and the final resumable optimizer/RNG checkpoint. Intermediate optimizer/RNG checkpoints are not retained. A later, differently scheduled horizon must be declared and run as a new experiment; appending updates to this annealed 60-second run cannot be relabeled as a fresh longer-budget comparison.

| Artifact | SHA-256 |
| --- | --- |
| Complete checkpoint ZIP | `5a788da44ffb2c5c032981da493144c2697e52afc687211754139da6be658ef1` |
| Exact GPU evidence JSON, 328,080 bytes | `aad46aa9a1c6fba06e74f7b4e560c9b9e496a0def4fa44bab1263fed7c920699` |
| Frozen equal-time trainer | `2eee44f09aee9d41cd90d728ed6b315f85f26ba8f090c1cd96183c373e108345` |
| Prospective protocol | `7e6d2e3f7e73c097a29c6d7d18f3470313c489c11e1692d4d0706518b1b1e676` |

The protocol was published at `9e62686601bd442a19d94c6306555ed87705472a`; the executed runner was published at `be6a4f10661b746c613df68a64f57fcf26e5eeee`. The sixteen model/scientific core files remain pinned to `b5bd460557a90f577e7da2d42071e74a27303d14`. Additional verification/report utilities were published at `c182852f7cfb81cb1d431a2b9c41c337ef218637`. Ordinary CI and numerical/recovery CI passed there; [numerical/recovery run 47684312473](https://github.com/FPC-effortless/cdl-attention-experiment/actions/runs/47684312473) passed all 62 tests and the 442-check original-operator audit. Those checks validate implementation properties, not the measured quality claim.

## What remains unresolved

This is one short, common-recipe development experiment. It does not characterize longer budgets, equal-FLOP scaling, architecture-specific tuning under matched search budgets, optimized COG kernels, another device, broader data, deployment memory/latency constraints or semantic task competence. A common time-based learning-rate recipe is controlled and reproducible, but need not be optimal for every architecture; faster models also take more optimizer and weight-decay steps under it.

The combined slow-state, bus and geometric candidates were not included in this five-arm timed pilot. Their existing 64-step evidence cannot be used to infer how they perform at equal time. A fair combined-model decision needs its own prospectively declared budgets and component controls. The original 3,072-step exposure-matched panel remains unfinished, and no trained semantic benchmark has run. Both questions remain open.

The next evidence needed for a broader decision is a predeclared set of longer fresh budgets, more independent training seeds and repeated execution orders, an exposure-matched run under the same implementation, and equal tuning effort for each architecture. Any kernel improvement must first pass numerical/causality/continuation checks and then be compared using the same timing scope. Language-loss preservation and task-level intelligence retention require separately stated criteria; no architecture is promoted or abandoned by this pilot alone.

## Reproduction and detailed records

- [Prospective protocol](EQUAL_COMPUTE_PROTOCOL.md) and [execution notes](EQUAL_COMPUTE_MOLAB.md)
- [Every measured seed, endpoint, paired contrast and threshold observation](evidence/gpu_equal_time_report.md)
- [Exact raw GPU evidence](evidence/gpu_equal_time.json)
- [Per-seed CSV](evidence/gpu_equal_time_per_seed.csv), [analysis JSON](evidence/gpu_equal_time_analysis.json) and [plot manifest](evidence/gpu_equal_time_plot_manifest.json)
- [Strict downloaded-archive verification](evidence/equal_time_cpu_verification.json) and [download identity](evidence/equal_time_download_verification.json)
- [Live notebook](https://molab.marimo.io/notebooks/nb_Sp7mBGJvo5tVWuWsoMVwmN)

```bash
python research/cog-mirage-walsh-002/verify_equal_compute.py \
  cog-equal-time-001-checkpoints.zip --out equal-time-verified.json
python research/cog-mirage-walsh-002/plot_equal_compute.py \
  research/cog-mirage-walsh-002/evidence/gpu_equal_time.json \
  --out-dir research/cog-mirage-walsh-002/evidence --prefix gpu_equal_time
```
