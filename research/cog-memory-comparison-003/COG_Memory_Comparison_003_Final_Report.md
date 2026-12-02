# COG Memory Comparison 003: completed training and follow-up diagnosis

All four approved fits completed 8,192 updates and 33,554,432 additional prediction targets each. Extra memory reads produced a small language-loss improvement, but explicit pairwise comparisons did not outperform independent processing of those reads. The pair mechanism has not earned its additional execution cost in this experiment.

## Verified execution

- Private Kaggle kernel: `eweewee2/cog-native-memory-compare-003-9401`, ID 148964535, version 1.
- Provider and driver both report completion; all four final receipts and evaluation gate agree.
- Hardware: two Tesla T4 GPUs; training PyTorch 2.11.0+cu130, FP32, TF32 disabled, three CPU threads per process.
- Driver wall time: 12,488.83 seconds (3.47 hours), within the approved 4.5-hour limit. Two continuously allocated GPUs would represent about 6.94 GPU-hours; this is an allocation estimate, not a billing receipt.
- Common starting checkpoint: seed 8242, 115,576,832 prior targets. Continuation seed 9401. Total historical plus continuation exposure is 149,131,264 targets per arm.
- Identical continuation data order, context 128, batch 32, fresh AdamW schedule and training budget. Every independent training window resets state.
- All four downloaded final checkpoint files match the original output manifest and final-evaluation checkpoint hashes. Executed-source archive contents match all 16 source digests. GPU preflight passed.
- The original external job was submitted once. This follow-up launched no additional external training job.

## Reserved-panel language results

The declared final evaluator ran only after all four fits completed. It scored 384 equal-length story windows, 49,152 targets per arm. Lower loss and perplexity are better.

| Configuration | Parameters | Loss, nats/target | Perplexity |
|---|---:|---:|---:|
| Continued original | 3,745,866 | 2.4502341443 | 11.591060 |
| Independent processing of four reads | 3,785,898 | **2.4478311325** | **11.563240** |
| Twelve directed pair comparisons | 3,792,298 | 2.4478449490 | 11.563400 |
| Parameter-matched wider original | 3,792,306 | 2.4498643556 | 11.586775 |

All means and all three prespecified 10,000-draw paired bootstrap intervals were independently reproduced exactly from the stored per-story losses. No raw final panel was reopened locally.

| Prespecified contrast: pairs minus control | Mean loss difference | 95% paired story interval |
|---|---:|---:|
| Original | -0.00238920 | [-0.00290927, -0.00185371] |
| Independent reads | +0.00001382 | [-0.00004301, +0.00006996] |
| Wider original | -0.00201941 | [-0.00255421, -0.00147929] |

Negative favors pairs. Pair comparisons improved perplexity by approximately 0.239% versus the continued original and 0.202% versus widening. There is no demonstrated pair advantage over independent reads. The intervals quantify variation across this panel's story windows; they do not quantify training-seed uncertainty. These three prespecified intervals are unadjusted for multiple comparisons.

Do not compare these final-panel losses directly with the earlier 2.5017 development loss: those are different panels, and all current arms received additional training.

## GPU training cost

These are measured training-step totals and peak allocated CUDA tensors for the actual microbatch/head-chunk configuration. Timing excludes setup, checkpoint writing and development evaluation. Allocated tensor peak excludes CUDA context and other process/driver or allocator-reservation overhead; it is not total GPU residency.

| Configuration | Timed training seconds | Targets/second | CUDA allocated peak | Training-time change vs original |
|---|---:|---:|---:|---:|
| Original | 5,232.98 | 6,412.11 | 235.61 MiB | — |
| Independent reads | 6,153.84 | 5,452.60 | 241.84 MiB | +17.60% |
| Pair comparisons | 6,620.61 | 5,068.17 | 247.39 MiB | +26.52% |
| Wider original | 5,254.13 | 6,386.30 | 237.62 MiB | +0.40% |

Pairs require 7.59% more training time than independent reads for indistinguishable panel quality. Pair CUDA allocated peak is 5.00% above original, while independent is 2.64% above. This does not conflict with the earlier 37.5% backbone saved-tensor increase: the earlier measurement deliberately excluded other large allocations and used a different workload.

Persistent logical sequence state remains 8,736 bytes for these models. The established state-ownership repair remains applicable. This run did not measure GPU prefill, GPU decode, serving workspace, batching throughput or restore latency. Earlier CPU timings are not substitutes for those measurements.

## Post-training path-removal diagnosis

We strictly loaded the final independent and pair checkpoints and evaluated six interventions on the previously used 192-story development panel (24,576 targets). There were no optimizer updates and no local access to the reserved final panel. Removing output weights changed only in-memory evaluation copies; original checkpoint hashes remain unchanged.

| Intervention | Development loss | Increase over intact checkpoint |
|---|---:|---:|
| Independent, intact | 2.39375025 | — |
| Independent, all added outputs removed | 2.39945748 | +0.00570723 |
| Pairs, intact | 2.39377039 | — |
| Pairs, relation output removed | 2.39401815 | +0.00024776 |
| Pairs, raw-content output removed | 2.39906052 | +0.00529014 |
| Pairs, both added outputs removed | 2.39948167 | +0.00571129 |

Both trained models use their added paths. On this reused panel, removing the direct read-content path is much more damaging than removing the relation output. That supports investigating simpler memory access first.

This is exploratory checkpoint dependence, not an ablated architecture retrained from scratch. Removing the relation output also removes its context-dependent processing; the intervention does not isolate pure cross-memory interaction. Nonlinear effects cannot be apportioned as additive contribution percentages. Removing all additions does not recreate the original control because the backbone co-adapted during training.

Local diagnostics used PyTorch 2.15.0+cpu and NumPy 2.1.3. Intact losses differed from recorded CUDA development losses by at most approximately 0.00000934 nats, below the declared compatibility tolerance of 0.0001. These local evaluation durations are not serving benchmarks.

## Design decision and remaining work

1. Keep the original COG as the serving-efficiency reference. The current small language gain does not yet justify adopting added runtime overhead for deployment.
2. Prioritize independent multi-read processing as the experimental memory candidate. Retain pair comparison as a control; do not promote it as a demonstrated relational-memory improvement.
3. Measure GPU prefill, decode, batching and complete memory residency on the trained checkpoints before deciding deployment value.
4. Test binding, correction, conflicting memories and composition with distractors. Context-128 next-token loss cannot establish long-context or graph-reasoning capability. Multiple independent seeds and matched attention/GRU references remain necessary for broader claims.
5. Keep the native sparse-compute requirement explicit. These four trained arms use dense feed-forward networks. Sparse top-2/top-5 conversion previously damaged the trained checkpoint; restoring quality through trained routing or a gradual conversion must be a separate controlled study, not an assumed property of this result.

No transformer block, SSM block or separate BDH model was inserted. COG's fixed memories remain native. The desired combination of useful sparsity, expressive memory interactions and efficient end-to-end serving has not yet been demonstrated.

## Reproduction and custody

The result bundle includes official final metrics, fit identities, receipts, stage logs, output/source hashes, GPU preflight, the independent statistical audit and the development-intervention script and outputs. A separate trained-checkpoint bundle preserves all four final optimizer/RNG checkpoints and executed source. Earlier retained training milestones remain on Kaggle and are not all duplicated in the final-checkpoint bundle.

Kaggle: https://www.kaggle.com/code/eweewee2/cog-native-memory-compare-003-9401

Source branch: https://github.com/FPC-effortless/cdl-attention-experiment/tree/research/cog-memory-comparison-003-20261201/research/cog-memory-comparison-003

The final panel was reserved for this experiment. The recorded manifest cannot establish whether an unrelated historical process ever accessed those source stories.
