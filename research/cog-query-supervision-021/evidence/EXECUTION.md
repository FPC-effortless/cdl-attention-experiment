# COG-QUERY-SUPERVISION-021 execution

## Approved and submitted once

The owner explicitly approved the previously presented exact private Kaggle bundle and bounded run on 4 December 2026. One provider request created kernel **149506428**, version **1**, at 06:01:32 UTC (07:01:32 Lagos).

Job: https://www.kaggle.com/code/eweewee2/cog-query-supervision-021-20261204-8f2b1caa6cd7

The latest verified status at this checkpoint is **QUEUED**, observed at 06:02:41 UTC. Actual CUDA allocation, parity, measured budget admission, and the 36 scientific fits remain pending. A queued job is not a completed or qualified experiment.

## Exact source and response reconciliation

The official SDK returned the ref as `/code/owner/slug`; the original local guard expected `owner/slug` and conservatively marked the response unconfirmed. The raw [launch receipt](LAUNCH_RECEIPT.json) is preserved unchanged. There was no second submission.

Read-only reconciliation pulled the exact version-1 source and provider metadata. Its driver SHA-256 exactly matches `13b32751e777fe77bb8cd16ef3386eda5955db4a1a69148fad927a8830edf6c6`, and its kernel ID matches the original response. Provider metadata confirms private, offline, GPU enabled, TPU disabled, NvidiaTeslaT4, and the pinned image. See [RECONCILED_LAUNCH.json](RECONCILED_LAUNCH.json).

The local launcher now recognizes only the known literal `/code/` prefix, preserves the raw response, and still requires the exact expected job and version 1. Nine focused launcher tests and 18 subchecks passed, including the observed response form and refusal to retry an unexpected response. The eight frozen research source/protocol files and running execution wrapper are unchanged by this local response-handling fix.

## Bound and remaining acceptance

The maximum remains 5,400 elapsed provider seconds on two T4s: 10,800 allocated GPU-seconds (three GPU-hours), with paid scaling disabled and sufficient free quota checked before the request. Both GPUs must pass actual numerical/streaming checks and full-cost calibration before either 18-fit shard begins. The source manifest and canonical paired matrix remain those in [BUILD_RECEIPT.json](BUILD_RECEIPT.json).

Complete result accounting, checkpoint custody, full matrix validation, and independent inference-only replay will be assessed after the exact version's output becomes available. No scientific score or architectural promotion is claimed at this queued checkpoint.
