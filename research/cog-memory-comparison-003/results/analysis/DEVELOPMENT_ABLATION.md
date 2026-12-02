# COG Memory Comparison 003: post-training development ablation

Exploratory diagnostic on the previously reused 192-story development panel (24,576 targets). No training updates were made and the reserved final panel was not read. All checkpoint, source and development-panel hashes were checked before use; strict state loading succeeded. Checkpoint files were not changed.

| Checkpoint | Intervention | Loss (nats/target) | Change from intact |
|---|---|---:|---:|
| independent | intact | 2.393750252 | +0.000000000 |
| independent | all added outputs zero | 2.399457480 | +0.005707229 |
| pairs | intact | 2.393770387 | +0.000000000 |
| pairs | relation output zero | 2.394018148 | +0.000247762 |
| pairs | raw content output zero | 2.399060523 | +0.005290136 |
| pairs | all added outputs zero | 2.399481672 | +0.005711285 |

The learned additional read paths affect predictions. In the pair checkpoint, removing raw-content output increases loss much more than removing nonlinear relation output. Removing all added output has nearly the same effect in the independent and pair checkpoints. This is compatible with the matched final result: adding access to memory helps modestly, while explicit pair processing has not demonstrated an advantage over independent processing.

This does not prove which mechanism produced the training improvement. Residual removal is a post hoc intervention on co-adapted weights, not retraining without that branch. Removing all new outputs does not recover the continued-original checkpoint. Relation-output removal also removes its context-dependent computation, so it is not a clean isolation of cross-memory interaction. The effects are nonlinear and should not be converted into additive attribution percentages.

Runtime: CPU PyTorch 2.15.0+cpu, NumPy 2.1.3, FP32, two threads. The source training/evaluation used CUDA PyTorch 2.11.0+cu130. Intact development losses differ from the official GPU values by approximately -9.34e-6 nats/target for both checkpoints, below the declared 1e-4 compatibility tolerance. These CPU values must not replace the official GPU final-panel results. Timings in the JSON are execution durations, not controlled serving benchmarks.

Output-head weights are nonzero in both models; exact norms are recorded in development_ablation_results.json. Norms alone do not determine functional importance.

Reproduction: run development_ablation.py with --source pointing to the frozen recovered cog040_memory_compare_003 directory, --output pointing to the downloaded cog-memory-compare-003 directory, --result pointing to a new JSON destination, and --threads 2. The source directory must retain the sibling cog040_native_sparse_impl reference implementation.
