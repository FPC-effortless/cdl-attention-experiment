# Observed GPU results: COG Walsh 002, matched step-64 prefix

6 December 2026. Scientific source: `b5bd460557a90f577e7da2d42071e74a27303d14`. Live notebook: [COG Walsh 002](https://molab.marimo.io/notebooks/nb_Sp7mBGJvo5tVWuWsoMVwmN).

## Completed work and remaining budget

All **36 arm/seed runs reached step 64**, with **2,097,152 target-byte presentations per run** and **75,497,472 total**. All 36 saved latest checkpoints were loaded into fresh model instances; full validation BPB reproduced **exactly**, with maximum absolute difference **0.0**. The strict archive verifier accepted all 36 actual checkpoint bundles, including corpus/source/configuration identities and the independently regenerated sampling plans.

These are **paused prefixes of a fixed 3,072-step schedule**, covering 2.0833% of its planned exposure. **No full-budget fit has completed.** The full panel remains 36 × 100,663,296 targets. The language noninferiority, architecture promotion and intelligence-retention gates remain false.

**Scope correction:** these loss observations are matched by exposure. They do not answer loss at equal training compute or hardware time. The recorded short-run timings cannot replace complete equal-time learning curves; no general rejection of a compressed architecture follows. A separate [60-second equal-training-time pilot](EQUAL_COMPUTE_PROTOCOL.md) tests whether extra updates available to a faster implementation compensate for lower quality per example.

Do not compare these losses directly with the original 001 screen. Although both checkpoints represent 2,097,152 target presentations per fit, original 001 used 1,024 optimizer updates at batch 4/context 512 and completed its own schedule; this panel used 64 updates at batch 32/context 1024 and remains inside its 307-step warmup. It also corrects initialization and changes component RNG construction. [Original completed 15-fit results](ORIGINAL_001_RESULTS.md) are kept separate.

## Actual environment and data

- GPU: NVIDIA RTX PRO 6000 Blackwell Server Edition; 101,975,851,008 device bytes.
- Python 3.13.11; PyTorch 2.11.0+cu130; NumPy 2.4.6; FP32; two PyTorch CPU threads.
- Pinned WikiText-103 revision: `b08601e04326c79dfdd32d625aee71d232d685c3`.
- Train stream: 541,096,899 bytes; SHA-256 `41804ed6e092c369f049a4a29114eea709e848b076cbb716d7a14e6945c336c1`.
- Validation stream: 1,148,008 bytes; all 1,148,007 adjacent-byte targets scored under the fixed reset convention; SHA-256 `a42356f6a8ff1d25daf25ec9db49e10a537c265581b61c74604bb63231dee719`.
- Only train/validation shards were retrieved. TEST was not loaded by 002.

## Current learning curves: descriptive prefix only

Lower BPB is better. SD is sample standard deviation across three training seeds. These values do not establish convergence or semantic competence.

| Arm | Stored parameters | Step 64 validation BPB mean ± SD | Mean training-loop seconds, 64 updates |
| --- | ---: | ---: | ---: |
| native | 1,077,504 | 6.710708 ± 0.115387 | 12.150 |
| walsh | 277,926 | 6.957192 ± 0.131137 | 12.165 |
| band | 277,926 | 7.016221 ± 0.055483 | 11.973 |
| dense_small | 277,704 | 6.969939 ± 0.099284 | 12.077 |
| transformer | 1,077,024 | 6.723360 ± 0.049301 | 1.081 |
| native_slow | 1,084,192 | 6.710598 ± 0.115367 | 15.393 |
| walsh_slow | 284,614 | 6.955640 ± 0.131035 | 15.460 |
| band_slow | 284,614 | 7.014179 ± 0.056221 | 15.106 |
| native_cross | 1,086,930 | 6.715027 ± 0.115977 | 46.215 |
| native_geo | 1,086,930 | 6.715008 ± 0.115968 | 46.144 |
| combined_cross | 294,040 | 6.962852 ± 0.125885 | 60.276 |
| combined_geo | 294,040 | 6.962808 ± 0.125958 | 61.048 |

The prefix does not show an earned quality benefit from the combined model. Its small current differences are not a basis for selecting an architecture before the declared horizon. Raw per-seed scores and paired intervals remain in the machine-readable receipt.

## Serving measurements on the same GPU

All rows below use the actual seed 17 step 64 checkpoint, batch 1, the same validation-byte prompt, 1024-byte context, 16 teacher-forced cached decode steps, eager FP32, one discarded warmup and three timed repetitions. Values are sample medians. There is no tokenization, sampling or claimed agentic task completion in this timing.

| Arm | Prefill 1024 bytes (ms) | Cached decode (ms/byte) | Prefill state: logical bytes | Prefill state: retained backing bytes |
| --- | ---: | ---: | ---: | ---: |
| native | 32.201 | 4.476 | 3,104 | 67,616 |
| walsh | 32.505 | 5.053 | 3,104 | 67,616 |
| band | 31.631 | 4.312 | 3,104 | 67,616 |
| dense_small | 33.990 | 4.654 | 3,104 | 67,616 |
| transformer | 2.369 | 2.099 | 1,048,608 | 2,621,472 |
| native_slow | 40.258 | 5.065 | 3,168 | 71,712 |
| walsh_slow | 40.400 | 5.551 | 3,168 | 71,712 |
| band_slow | 39.577 | 4.768 | 3,168 | 71,712 |
| native_cross | 207.083 | 5.227 | 4,004 | 35,748 |
| native_geo | 204.177 | 5.116 | 4,004 | 35,748 |
| combined_cross | 246.089 | 6.170 | 4,068 | 37,796 |
| combined_geo | 267.080 | 6.542 | 4,068 | 37,796 |

Walsh has 74.2065% fewer total stored parameters than Native HH, but these measurements show **no training-loop or prefill speed win**: mean 64-step training time is 12.165 s versus 12.150 s, and cached decode is slower. The combined geometric model's measured prefill is 8.29× native in this eager implementation. This is a device/implementation/workload result, not an architecture-independent speed theorem.

Whole-model weight compression does not imply equal compression of training allocation or carried state. Native HH retains 3,104 logical state bytes; plain Walsh/Band retain the same 3,104. Slow state increases this to 3,168; the complete combination uses 4,068. At this context the compact-clone operation reduced native backing allocation from 67,616 to 3,104 bytes without changing continuation; its measured cost was 0.0826 ms. The receipt also measures a more aggressive per-token compaction policy separately, including its cost. Python objects and allocator reserves are outside tensor-storage counts.

## Engineering and evidence verification

- The original independent operator audit passed 442 numerical/gradient/causality/continuation checks.
- The current local suite passed 35 tests, including strict receipt negative cases.
- All 12 actual CUDA variants passed finite-update, causality and compact-continuation admission checks.
- All 36 latest trained checkpoints replayed full validation exactly in fresh model instances in the same GPU session. This is checkpoint replay, not external replication.
- All 36 downloaded bundles passed `verify_results.py` on CPU, including restricted checkpoint loading, expected source/corpus hashes, sampler plan regeneration, checkpoint/metric identities, and matching framework/hardware records.
- No semantic benchmark was run on these trained weights. The semantic scoring/serialization adapter has engineering tests only.

## Checkpoint export

The exported checkpoint package contains all 36 inner ZIPs and the complete GPU receipt. Every inner ZIP has `run.json`, `sampler_starts.npy`, `metrics.jsonl`, `latest.pt`, `best.pt`, `progress.json` and `final.json`. Its delivered size is **430,673,107 bytes** and SHA256 is `f782dd63284266c7ca97853bff1b2659d2571929e300d458722432e190748310`. The complete package was saved successfully.

The outer package omits duplicate Git-backed source files; their exact scientific commit and manifest hashes remain in the run identities. The originally downloaded source copies were checked against the pinned manifest before omission. All checkpoint ZIP bytes and the GPU evidence bytes are unchanged.

At step 64, `best.pt` is still step 0 because checkpoint selection occurs only at predeclared 256-step opportunities and the final horizon. **Use `latest.pt` for the trained step 64 weights.** Resume preserves the full 3,072-step learning-rate schedule, optimizer, RNG and sample plan. Changing the source or numerical environment is rejected by the trainer.

The raw GPU receipt predates the successful download and save, so its contemporaneous archive-availability limitation is superseded by [the export receipt](evidence/checkpoint_export.json). Its original bytes are preserved.

## Full-budget continuation

The observed total training-loop time was **927.265 s**; training-time validation added **265.786 s**. A linear projection from these step times gives **12.36 GPU-hours** for the complete serial training loops, before future validation/checkpointing/export/replay. This estimate is not completed work and may change under longer execution.

The reusable [MoLab launcher](molab.py) and [operating notes](MOLAB.md) provide the 64→256→1024→3072 stages. A completed full-budget panel must pass the strict verifier before interpreting the 1% language-loss noninferiority rule. Walsh-specific or geometry-specific benefit requires an improvement, not merely a noninferiority flag. Preserved intelligence additionally requires a frozen semantic task suite on which the native reference demonstrates competence.

## Machine-readable records

- [Full GPU receipt](evidence/gpu_stage64.json): raw admission checks, 36 results, 36 replays and 12 serving profiles at 128/512/1024 contexts.
- [Compact numerical summary](evidence/gpu_stage64_summary.json).
- [Strict verifier output](evidence/gpu_stage64_verification.json).
- [Checkpoint export identity](evidence/checkpoint_export.json).
- [Local 35-test receipt](evidence/local_suite_final.json).
