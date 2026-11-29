# COG-040 Kaggle continuation

Current status: GPU training is running. See [timestamped status](../cog-thread-handoff-20261129/KAGGLE_STATUS.json) and [thread handoff](../../COG_THREAD_HANDOFF.md). Versions 3 and 4 accidentally duplicate the campaign. Do not submit another GPU run. GQA seed 9503 has completed pass 18 in the observed logs; remaining models are not all complete.

## Historical setup status (superseded)


The private input dataset is ready and version 2 of the private notebook contains the verified inputs. All six original checkpoint hashes are pinned in manifest.json. The Kaggle source was pulled back and matched exactly.

Launch is currently blocked by Kaggle's maximum of two batch GPU sessions. An earlier version was accepted without its input dataset while dataset creation was pending and remains queued. That version cannot perform training. The corrected version 2 was saved without executing. Subsequent GPU launch attempts were rejected by the batch-session cap.

The corrected notebook requests T4 GPUs and schedules up to two models concurrently. The three seeds each have a COG and GQA continuation. Each model begins from nine passes and trains through pass 18 at learning rate 0.0005, batch 128, FP32, clip 1 and the original optimizer moments. COG uses 24 address coordinates and 32 payload coordinates. Runtime checks compare CPU and GPU outputs before training, and checkpoints are written after every full pass. Final evaluations use the same original audit and fresh panel as COG-039.

No new model has completed GPU training in this submission.
