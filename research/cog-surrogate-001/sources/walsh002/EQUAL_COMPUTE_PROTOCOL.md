# COG-EQUAL-TIME-001: preregistered compute-frontier pilot

Frozen design: 6 December 2026, before this new timed training campaign. This is an additive experiment. The existing `PROTOCOL.md`, scientific model source and earlier evidence remain unchanged. Historical 001 results and the 002 step-64 GPU observations were available when designing this pilot; no new protected evaluation split is accessed.

## Question and distinct budgets

Can a model that learns less effectively per training example compensate by processing more examples within the same measured training time? A fixed-exposure result cannot answer this question by itself.

| Comparison | Held equal | What may differ | Supported interpretation |
|---|---|---|---|
| Existing equal-data experiment | Ordered target-byte presentations, batch/context, paired seed and update horizon | Hardware training time, executed operations, parameter count | Learning quality at matched exposure under that recipe |
| This equal-hardware-training-time pilot | Measured synchronized training wall seconds on the same GPU/software/precision and data pipeline | Completed updates, target presentations, executed FLOPs | Quality attainable within this implementation's hardware training-time budget |
| A future equal-FLOP comparison | Audited total executed training operation count at a declared FLOP convention | Wall time, exposure, kernel efficiency | Quality per measured/estimated arithmetic budget under its stated accounting |

This pilot is **equal training wall time**, not equal FLOPs, equal energy, equal total lifecycle time or a verdict on optimized architecture families. Parameter counts and dense `6ND`-style formulas do not establish actual training FLOPs for these recurrent, triangular-solve and banded operators. Any later FLOP report must declare operator coverage, forward/backward/optimizer scope, counting convention and unsupported operations. Partial profiler counts must remain labeled partial. No energy result is inferred.

## Frozen experimental panel

- Five primary configurations: `native`, `walsh`, `band`, `dense_small`, `transformer`.
- Three paired seeds: **17, 29, 43**; **15 fits total**.
- Fresh model and optimizer initialization for every fit, from the source-pinned corrected 002 model implementation. Do not continue the step-64 checkpoints: their learning-rate schedule answers a different question.
- Model scientific source: commit `b5bd460557a90f577e7da2d42071e74a27303d14`; source-manifest SHA-256 `7a1d6d3cd68106262997468f7ba7aa93f79f6731d60aaa8da5adc74b446b5a54`.
- The additive timed runner's exact source and protocol SHA-256 must be recorded before execution. A later orchestration commit does not silently change the scientific model pin.
- Dataset: `Salesforce/wikitext`, `wikitext-103-raw-v1`, revision `b08601e04326c79dfdd32d625aee71d232d685c3`. Retain the existing UTF-8 row-plus-newline encoding and verified official train/validation byte streams. No TEST loading, alternate corpus or cherry-picked validation excerpt.
- **Batch 32, context 1,024, FP32**, identical optimizer settings: AdamW peak LR `3e-4`, betas `(0.9, 0.95)`, weight decay `0.1`, gradient clipping norm `1.0`. Preserve the existing model implementations, deterministic settings and disabled TF32.
- Each sampled window resets training state as in the original 002 trainer. This pilot does not introduce a different persistent-history training regime.

### Final budget and observation points

Each fit has one fixed **60.0-second training-time horizon**, with observations at cumulative training times **15.0, 30.0 and 60.0 seconds**, plus initial validation at time zero. These are progress checkpoints within one schedule. They are not three separately trained, separately scheduled models.

The planned total is **15 fits × 60 seconds = 900 seconds (15 minutes) of timed training**, plus the explicitly reported final-update overshoots. Warmup, model construction, data preparation, validation, checkpointing, verification, export and notebook overhead add wall time; 15 minutes is not a promise of elapsed notebook duration or provider billing.

## Paired input streams and order control

Within each seed, all architectures receive the same deterministic ordered stream of training window starts. Faster models consume longer prefixes. This is deliberate: equal time does not imply equal exposure. The sampler is indexed by completed update and depends only on the paired seed and dataset, never architecture, validation loss, elapsed time, or how many calls a particular implementation makes. Record consumed-prefix hashes, update counts and exact target counts at every checkpoint. Preserve the sampler RNG/cursor for recovery.

Use the following frozen counterbalanced arm order, running each fit serially through all its time checkpoints before starting the next fit:

| Seed block | First | Second | Third | Fourth | Fifth |
|---|---|---|---|---|---|
| 17 | native | walsh | band | dense_small | transformer |
| 29 | transformer | walsh | dense_small | native | band |
| 43 | band | dense_small | transformer | native | walsh |

Every arm has mean position three across the three seed blocks. This controls simple linear within-block order drift; it does not eliminate all thermal, clock, co-tenancy or nonlinear order effects. Record actual order, start/end times, GPU identity, driver/runtime/software versions and any observed contention. Do not introduce another research job on the same GPU during a timed fit. If the runtime changes or measurement validity is lost, preserve the interrupted evidence and flag the block; do not silently substitute favorable reruns.

## Warmup and the measured clock

Before timing each fit, execute exactly **two disposable full-shape optimizer warmup steps**. Restore model weights, optimizer state and CPU/CUDA RNG to the pre-warmup state. Leave the scientific sampler cursor unadvanced. Verify the restored state and record warmup elapsed time and warmup operations separately. These warmup steps are engineering work, not extra learned exposure available to one architecture.

The timed region includes **batch gathering, host-to-device transfer, forward computation, loss, backward computation, gradient clipping and optimizer update**, with CUDA synchronization at its boundaries and a monotonic wall clock. Accumulate these measured update durations. Do not substitute asynchronous launch time or GPU-kernel-only events for the specified clock. The same input preparation and synchronization policy applies to all arms.

Model construction, data acquisition, initial validation, disposable warmup, checkpoint serialization, export and intermediate/final validation remain outside this training timer. Record them in separate phase totals and also report end-to-end elapsed fit time. This isolates the training-budget question while keeping startup and evaluation costs visible. A 60-second pilot can be sensitive to startup/warmup and cache behavior, so retain per-update timing rather than only a final throughput number.

## Learning-rate schedule by budget fraction

The schedule is defined by accumulated training time **at the start of each update**, with the same 60-second horizon for every arm. Let `t` be that time, clipped to `[0, 60]`, and let `peak = 3e-4`.

```text
if t <= 6:
    lr = peak * max(0.01, t / 6)
else:
    fraction = (t - 6) / 54
    lr = peak * (0.1 + 0.9 * (1 + cos(pi * fraction)) / 2)
```

Thus warmup occupies 10% of the time budget, the first update has a positive floor of 1% of peak, and cosine decay approaches 10% of peak at the final horizon. Record each applied LR and cumulative start time. A faster arm completes more updates in each time segment; an update-index schedule would otherwise place arms at different portions of the schedule at equal time.

Validation at 15 or 30 seconds does not reset warmup, rescale the horizon, rewind the optimizer or restart the sample stream. Do not choose a different peak LR for a favored model after observing this pilot. A later matched tuning study is a separate experiment.

## Time boundaries, recovery and failures

At each observation boundary, finish the first complete optimizer update that crosses the boundary. Record nominal budget, actual cumulative training seconds, completed updates, last-update duration and overshoot. An individual checkpoint's overshoot must be no more than its crossing update duration. Never interrupt an update, truncate its gradients or prorate its quality. If one exceptionally long update crosses multiple boundaries, record that the same state covers those boundaries and flag the resulting poor time resolution; do not fabricate separate states.

Stop training only after the first complete update crossing 60 seconds, except for numerical failure, allocation failure or runtime interruption. Do not stop on reaching a desirable loss, matching a rival or performing poorly. Every scheduled fit is retained, including failures.

Checkpoints must contain model/optimizer/RNG/sampler state, consumed-prefix identity, accumulated measured training time, LR position, phase costs, timing trace, source/data/numerical identities and all prior evaluation results. Checkpoints and exported bytes receive hashes. Resume must preserve the existing cumulative training clock and 60-second schedule; a new runtime's cold-start engineering warmup must be separately identified and must not update the scientific state or sample cursor. Interrupted/restarted observations are labeled so startup changes cannot masquerade as architecture effects.

## Evaluation and predeclared endpoints

At initialization and the three fixed time boundaries, evaluate the full official validation byte stream with the unchanged evaluation convention: context 1,024, batch 32, every adjacent-byte target counted exactly once, including the final remainder. Use the terminal checkpoint at each boundary; do not select a different checkpoint using a model's validation curve. Preserve all per-seed observations.

The primary pilot endpoint is validation BPB at the nominal **60-second boundary**, with actual elapsed training time and overshoot beside it. The 15/30-second observations describe learning trajectories. Report paired absolute and relative BPB differences for Walsh versus Native, Band and Dense-Small, and for each compressed arm/A0 versus Native. The named contrasts and endpoint list are frozen before the pilot; retain the whole table rather than selecting favorable pairs or times.

Report three-seed means, individual seed differences and descriptive paired uncertainty. If a t interval is used, label its three-seed assumption and exploratory multiple-comparison setting. The pilot carries no formal universal architecture-promotion rule. A missing or failed fit cannot be dropped from the planned denominator or replaced by a conveniently successful seed.

### Time to quality and catch-up

The two prespecified quality thresholds are **3.0 BPB** and **2.8 BPB**; lower is better. For each threshold/arm/seed:

1. If initialization already meets the threshold, report attainment at time zero.
2. Otherwise report the first **observed** qualifying validation endpoint and the previous observed endpoint as an observation bracket, using actual cumulative times and nominal checkpoint labels.
3. If no measured endpoint qualifies by the final boundary, report right-censored observed attainment at the final actual training time. Do not report a fabricated time-to-quality or a finite speedup against an arm that never qualified.

There is no linear interpolation and no extra validation triggered by apparent proximity to a threshold. These are coarse, first-observed-endpoint brackets: loss need not be monotone, and a model might cross a threshold and regress between observations. The bracket does not prove the first continuous-time crossing lies inside it; right censoring does not prove there was no unobserved earlier excursion.

Also report whether the candidate's paired BPB gap versus the same-time reference closes, reverses or persists at the predeclared observations. A smaller gap is trajectory evidence; a reliable claim of catching up requires actual observed quality and uncertainty, not a throughput extrapolation. Reaching a threshold never changes the stopping budget.

## Interpretation and extensions

This pilot can show that a model processes more or fewer examples and achieves better or worse development BPB at the same measured training-time budget on the tested implementation. A faster model is permitted to learn from more examples. A slower model is permitted to make better use of each example. Both mechanisms remain visible through the equal-data and equal-time records.

The historical step-64 GPU records already show approximately 12 seconds for 64 updates in the primary COG implementations and approximately 1.08 seconds in historical A0. This motivated an equal-time experiment; it is not the outcome of this new schedule. The existing step-64 run is still an early prefix of a 3,072-update schedule. Do not pool it with this pilot or equate its incomplete warmup with this pilot's 10% time warmup.

Even fifteen complete 60-second fits remain a small compute-frontier pilot. They do not settle asymptotic learning curves, longer training, language understanding, agentic memory, out-of-distribution reasoning, energy use or optimized-kernel potential. Full-budget equal-exposure work and genuinely qualifying semantic tasks remain separate evidence requirements.

A proposed **120-second extension** requires a separately frozen 120-second horizon, observation boundaries and accounting before its new training starts. Do not append 60 seconds to the completed decayed schedule and relabel it as the same 120-second experiment. A fresh 120-second schedule changes earlier learning rates and is a separate curve. If its selection is informed by this pilot, label it follow-up development and retain the complete 60-second panel. Do not switch final-test definitions or selectively extend only a favorable model while describing the result as a matched five-arm comparison.

## Required evidence package

Preserve this protocol/hash, additive runner source/hash, unchanged model source pin, corpus byte hashes, exact environment/order, initial and checkpoint scores, applied-LR/per-update timing traces, exposure/sample-prefix hashes, phase costs, peak memory observations, all failures, checkpoint/optimizer/RNG/sampler bundles, ZIP/member hashes and independent inference replay. Report numerical correctness, observed training, replay and durable byte custody as separate verification steps. No source edit, protected TEST access, automatic merge, release or upload is implied by this document.
