# COG-QUERY-SUPERVISION-021 execution

## Completed experiment and qualification decision

The exact approved version completed on **two Tesla T4 GPUs**. All **36 scientific fits** completed the frozen **2,700 updates at batch 32**, totaling 97,200 optimizer updates and 3,110,400 history presentations. Both 18-fit shard processes returned zero. Worker elapsed time was **1,869.73455 seconds (31 minutes 9.7 seconds)**. The first preserved terminal observation is **COMPLETE at 06:49:28 UTC / 07:49:28 Lagos on 4 December 2026**, with no provider failure reported. See [PROVIDER_STATUS.json](PROVIDER_STATUS.json), [original runtime](gpu/runtime.json), [admission](gpu/admission.json) and [execution receipt](gpu/execution.json).

Independent inspection verified all 36 terminal and 36 step-900 checkpoints. Inference-only CPU replay reproduced all recorded outcomes across 288 panels, 73,728 counterfactual families and 368,640 ordered-pair predictions, with zero outcome-field disagreements. No optimizer update was performed during that review. See the [independent review](final-review/INDEPENDENT_RESULT_REVIEW.md) and [completion record](final-review/REVIEW_SUMMARY.json).

The experimental record is accepted as complete and reproduced. **This COG configuration does not qualify:** it fails the frozen near competence criterion in every contributor-supervision condition. Attention at 5% and 100% auxiliary contributor supervision passes that criterion in all three seeds and is faster in the recorded implementation. The [result](../RESULT.md) gives accuracy, cost and scope. These are study-specific findings, not an external replication or general architecture promotion.

## Approved and submitted once

The owner explicitly approved the previously presented exact private Kaggle bundle and bounded run on 4 December 2026. One provider request created kernel **149506428**, version **1**, at 06:01:32 UTC (07:01:32 Lagos).

Job: https://www.kaggle.com/code/eweewee2/cog-query-supervision-021-20261204-8f2b1caa6cd7

The ceiling was 5,400 elapsed provider seconds on two T4s: 10,800 allocated GPU-seconds (three GPU-hours), with paid scaling disabled and sufficient free quota checked before submission. The worker's measured interval is not a provider billing or startup-inclusive quota receipt. There was one submission, no retry, no new version and no additional scientific run.

## Exact source and response reconciliation

The official SDK returned the ref as `/code/owner/slug`; the original local guard expected `owner/slug` and conservatively marked the response unconfirmed. The raw [launch receipt](LAUNCH_RECEIPT.json) remains unchanged. There was no second submission.

Read-only reconciliation pulled the exact version-1 source and provider metadata. Its driver SHA-256 exactly matches `13b32751e777fe77bb8cd16ef3386eda5955db4a1a69148fad927a8830edf6c6`, and its kernel ID matches the original response. Provider metadata confirms private, offline, GPU enabled, TPU disabled, NvidiaTeslaT4 and the pinned image. See [RECONCILED_LAUNCH.json](RECONCILED_LAUNCH.json).

The local launcher now recognizes only the known literal `/code/` prefix, preserves the raw response, and still requires the exact expected job and version 1. Nine focused launcher tests and 18 subchecks passed. This response-handling fix did not change the eight frozen source/protocol files or the submitted driver. The source manifest remains `8f2b1caa6cd714ea25abf5fe0dd2d14c20e3648524b2404513cb94f105472d29`; see [BUILD_RECEIPT.json](BUILD_RECEIPT.json).

## Actual admission and exposure

Both actual devices passed the source-bound CUDA calibration before the two shards began. The recorded conservative requirements were 2,580.77 and 2,792.25 seconds against 5,144.76 seconds remaining after calibration and the outer save reserve. Both complete shards were admitted. Runtime records identify torch 2.11.0+cu130, CUDA 13.0 and two Tesla T4s. The original [device-0 calibration](gpu/calibration_0_calibration.json) and [device-1 calibration](gpu/calibration_1_calibration.json) retain numerical, streaming and full-cost measurements.

Calibration performed 256 engineering optimizer updates across both devices; these add zero scientific fits. All scientific conditions received 86,400 history presentations per fit. Paired arms reuse the same three history schedules: the 3,110,400 aggregate count is exposure, not 3,110,400 unique histories. The [complete report](../RESULTS.md) preserves every seed and evaluation panel, and [MEASUREMENTS.csv](../MEASUREMENTS.csv) preserves all 144 profiling rows.

## Retrieval recovery

An hourly follow-up ran in a separate environment that lacked access to the original workspace, installed SDK and working provider connection. It recorded an infrastructure retrieval blocker in [PR comment 7403667645](https://github.com/FPC-effortless/cdl-attention-experiment/pull/161#issuecomment-7403667645) and paused itself. That comment remains a historical observation; it was not evidence that the GPU experiment failed.

Read-only inspection from the original execution environment subsequently observed the same exact version running and then complete. A local serial collection process was stopped while downloading after completion. The read-only parallel downloader then retrieved all 210 files across all three output pages, with zero failures. Previously downloaded files were reused only after matching their worker-envelope SHA-256 values. All 209 manifest-listed members plus the manifest itself, all eight approved source hashes, the execution source identity and all 36 scientific receipts passed verification. The original worker directory was preserved unchanged.

The [download receipt](DOWNLOAD_RECEIPT.json), [output verification](OUTPUT_VERIFICATION.json), [actual parallel downloader](../launch/download_existing.py), [bounded collector](../launch/collect_existing.py) and [historical monitor snapshot](retrieval/monitor_snapshot.py) preserve the recovery. The historical monitor is an exact environment-specific snapshot; use the parameterized downloader for retrieval in a separately configured environment. Credentials, signed output URLs and unrelated account inventories are excluded. The follow-up remains paused because this run is now complete.

## Durable custody

The complete immutable worker envelope and four provenance files were packaged into a deterministic 214-member ZIP. All 72 scientific checkpoints are included. The [creation manifest](checkpoint-parts/MANIFEST.json) records the 27 archive parts and their SHA-256/Git blob identities. The ZIP is 27,503,006 bytes, SHA-256 `ad322ec2abc9d01f08f5a1153456684406bfaf622d659b93e12beb02f53396d1`.

Archive commit `732111ab66584b111db2f5ee5028b5db2ec6ee3d` was read back through unauthenticated public GitHub URLs. All 27 parts, reassembled ZIP, CRC, exact member coverage and every member hash passed. The [remote custody receipt](REMOTE_CUSTODY.json) completed at 07:09:54 UTC (08:09:54 Lagos). The creation manifest remains unchanged with its creation-time local-only status; the later receipt establishes remote custody. [Archive instructions](checkpoint-parts/README.md) explain retrieval and reconstruction.

The dedicated and general source CI had passed at `ba42f1a22db7a1ed64fc905a55e665267565396e`. Result acceptance rests additionally on actual complete T4 execution, full matrix validation, all-checkpoint inspection, independent outcome replay and remote byte verification. Scientific source and the prospective protocol remain frozen throughout closeout.
