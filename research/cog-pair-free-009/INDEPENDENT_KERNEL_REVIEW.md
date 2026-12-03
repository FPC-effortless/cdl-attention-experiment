# Independent mathematical and implementation review

The coordinating agent delegated an independent reverse-mode derivation before implementing the analytical reference. The reviewer derived the same five input gradients without matrix inversion and separately checked FP64 gradients against autograd for lengths0/1/5/7/13, including unnormalized random keys and alternating gates0/1. The reviewer reported maximum absolute error5.68e-14. Those independent checks were performed outside this package; the reproducible CPU_CHECKS.json tests provide this package's own executed evidence.

After implementation, the reviewer read `reference.py`, `fused_forward.py`, `test_candidate.py` and `gpu_validate.py`. No substantive defect was found in the checkpointed gradient equations, reverse checkpoint order, forward-state backing deduplication, independent value tiles, masked key/value tails, or post-write read.

Two interpretation boundaries remain explicit. Checkpoint/recomputed-state backing is a named tensor subset, not peak allocator or total training memory. The prepared GPU validator covers tiles8/16/32 with four warps; the additional tile64/eight-warp launch options are outside that grid. The reviewer did not execute CUDA, alter the frozen007/008 sources, train a model or submit an external experiment.

Subsequent coordinator checks executed the kernel body through the CPU/NumPy interpreter across24 cases and compiled15 sm75 cubins offline. These are separately reported engineering checks and do not upgrade the review to actual CUDA execution or a performance result.
