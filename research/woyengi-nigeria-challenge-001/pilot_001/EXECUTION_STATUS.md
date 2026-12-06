# Pilot 001 — execution checkpoint

**6 December 2026, 13:18 WAT (Africa/Lagos). Status: SUBMITTED / QUEUED. No completed model inference or training result is available.**

## Observed provider state

Kaggle accepted the bounded private inference job at 12:25:56 WAT as kernel `150011758`, version `1`, under `eweewee2/woyengi-nigeria-pilot-001-20261206-38f6e325e715`. A subsequent exact-version read confirmed the submitted source SHA256, image, private setting, GPU setting, internet setting and requested T4 machine shape.

At **12:44:16 WAT**, the provider reported `QUEUED`. Its quota response showed 108,000 seconds allowed, **0 seconds used**, **0 seconds reserved**, and paid scaling disabled. These are provider observations at that time, not a forecast or a promise of immediate GPU availability. See [the status and quota receipt](kaggle_prepared/STATUS_AND_QUOTA_20261206T114416Z.json).

An exact-version recovery read at **13:18:20 WAT** found **zero output files**, no failure message and no provider-read errors. It retained the incomplete recovery receipt under [recoveries/version1_005/](recoveries/version1_005/RECOVERY.json). The earlier `version1_001`, `version1_002`, `version1_003` and `version1_004` observations are preserved. This is evidence of a pending run, not evidence of successful inference or an application failure. This newer read did not refresh the quota response quoted above.

The installed SDK exposes status and a failure message but no queue position or additional admission reason. [Kaggle's notebook documentation](https://www.kaggle.com/docs/notebooks) says free GPU availability is limited and jobs can queue. That general statement does not identify this job's specific delay.

## What is ready

| Component | Actual status |
| --- | --- |
| Development panel | Acquired and hashed: 48 records, 12 source questions in four languages |
| Model identity | Two public repositories pinned to full immutable revisions |
| Runner | Frozen; nine engineering tests passed; prompt/reference separation reviewed |
| Submission | Accepted once; exact saved version/source reconciled |
| Analysis | Implemented; five engineering tests passed; fixed denominator, model identity and source-group handling reviewed |
| Output recovery | Implemented and exercised read-only against the queued version; no model outputs yet |
| Baseline accuracy | **Unmeasured** |
| GPU timing and memory | **Unmeasured** |
| Trained Woyengi candidate | **Not produced in this pilot** |
| Competitive superiority | **Not established** |

The earlier starter scorer also passed ten engineering tests. Constructed launcher/recovery tests are recorded separately in their tooling reports; none are model-performance measurements or independent external research validation.

## Bounded execution and follow-through

The submitted job requests at most 1,800 provider runtime seconds, with a conservative allocation ceiling of 3,600 GPU-seconds for two T4s. It runs the two baselines sequentially on one GPU using NF4 weights and float16 compute. The second allocated GPU is unused. Queue time and actual inference/runtime accounting must remain separate.

A dedicated hourly recovery check was created, but **its first scheduled execution could not reach Kaggle or PyPI and paused the watch**. It also lacked the pinned Kaggle SDK. The scheduled run did not establish a new live provider status and made no provider mutation. The [watch observation](RECOVERY_WATCH_STATUS.json) corrects the earlier statement that background recovery was active. The current live session has the SDK and can reach Kaggle; its newer exact-version receipts are the authority for the queued state. This access does not repair the scheduled environment. Existing research schedules are unchanged.

## Interactive fallback and training preparation

The [MoLab notebook](molab/interactive_pilot.py) is a separate interactive wrapper around the original pinned inference inputs and runner. The original Kaggle source remains unchanged. The fallback records actual MoLab hardware and cannot establish a T4 timing result. Its execution budget is 1,800 seconds; no training is included. MoLab sign-in is required in the current browser, and no notebook, GPU allocation or model inference has been created there.

The fallback must not duplicate the existing job. First recover a terminal original and assess its evidence, or establish acknowledged cancellation before fallback inference. If the original completes with usable outputs, use them. The supplied admission template is deliberately non-admitting; a valid operator receipt can be produced only from actual provider observations and a verified free MoLab allocation.

Preparation of [training experiment 001](../training_001/) is separate from baseline execution. Its first objective is a bounded language-adapter qualification on licensed original Aya training annotations. Dataset preparation and local code checks are not model training, native-language validation or a performance improvement. Actual GPU admission and the choice to train remain conditional on observed baseline/runtime evidence.

When outputs become available, run the frozen analyzer on the recovered bytes and report full coverage, errors, invalid generation, strict generated-label accuracy and the separate A–D choice diagnostic. Preserve failed and partial evidence. Respect current disclosure restrictions and authorized custody before publishing any recovered artifacts.

The first scientific decision remains open: whether either unchanged baseline has useful enough language and instruction-following capability to justify the next adaptation experiment. A 12-question development panel cannot establish broad Nigerian-language competence, customer-support reliability, a COG advantage or a model that beats the named competitors.
