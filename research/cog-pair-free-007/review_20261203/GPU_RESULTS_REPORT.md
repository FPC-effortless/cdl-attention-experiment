# COG007: verified GPU operator results

The private Tesla T4 run completed all **40 measurement cells** and **8 CUDA parity cases**. The pair-free serial recurrence improved isolated carried decode, but its reference prefill and backward were substantially slower. The affine scan did not improve either measured prefill speed or training memory. The indexed specialization was faster for prefill, with supplied addresses and a different structural function.

These are measured memory-operator results. They do not establish better goal retention, task completion, a learned sparse router, or a full-model serving speedup. No model was trained in this run.

Provider: [eweewee2/cog-pair-free-007-operator](https://www.kaggle.com/code/eweewee2/cog-pair-free-007-operator), kernel 149219022, version 1. Torch 2.11.0+cu130, CUDA 13.0, float32, key width 24, value width 32. Measurement duration **26.88 seconds**; driver duration **44.46 seconds**.

## Latency

Median synchronized wall time across five repetitions after three warmups. Prefill and forward-plus-backward process 512 events per stream. Decode is the mean batch-step latency within each 128-step carried-state repetition, reported at the median repetition. Batch 16 figures are per batch step, not per individual stream.

| Implementation | Prefill B1, ms | Prefill B16, ms | Forward+backward B1, ms | Forward+backward B16, ms | Decode B1, µs/batch step | Decode B16, µs/batch step |
|---|---:|---:|---:|---:|---:|---:|
| Original chunk32 | 10.973 | 11.043 | 39.921 | 40.186 | 777.64 | 795.76 |
| Pair-free serial | 109.528 | 115.055 | 540.081 | 548.144 | 289.82 | 303.54 |
| Pair-free affine32 | 20.273 | 27.717 | 96.665 | 109.537 | 380.20 | 404.93 |
| Indexed, supplied routes | 2.917 | 3.586 | 10.962 | 14.851 | 381.45 | 479.27 |

For the same dense recurrence, serial decode was **2.68× faster at batch 1** and **2.62× faster at batch 16** than calling the original chunked implementation for one event at a time. This supports a specialized decode implementation of the same model. It does not require adding another architecture.

That result reverses for prefill: serial was **9.98× / 10.42× slower** at batches 1/16. Forward-plus-backward was **13.53× / 13.64× slower**. The current serial reference is therefore not an efficient complete replacement across execution modes.

The pair-free affine32 scan was **1.85× / 2.51× slower** for prefill. Its feature-space matrix composition removes token-pair matrices but adds substantial computation and intermediates.

## Allocated memory

Below are peak allocation increments over each trial's live baseline at batch 16. They include outputs and, in the backward mode, retained differentiation intermediates and gradients. The baseline includes fixture inputs and persistent CUDA allocations already initialized by this process; increments are not total GPU use or full-model training memory. MiB means 1,048,576 bytes; KiB means 1,024 bytes.

| Implementation | Prefill 512 peak increment, MiB | Forward+backward 512 peak increment, MiB | Returned prefill state backing, KiB | Decode peak increment, KiB |
|---|---:|---:|---:|---:|
| Original chunk32 | 2.234 | 10.798 | 48 | 104.5 |
| Pair-free serial | 2.051 | 31.530 | 48 | 102.0 |
| Pair-free affine32 | 13.026 | 416.017 | 1536 | 184.5 |
| Indexed, supplied routes | 6.278 | 21.774 | 48 | 10.5 |

Logical state is **3 KiB per stream**, or 48 KiB for batch 16, for every arm. Affine prefill returns a view retaining its 32-event chunk, so its actual directly retained backing is **32× the logical state**: 96 KiB per stream or 1.5 MiB at batch 16. Copying the final state into compact storage could remove that retained-view overhead, but that change was not tested here and would not by itself remove training intermediates. Affine32's batch 16 backward peak increment was **38.53×** the native operator's increment.

The supplied-route indexed scan was **3.76× / 3.08× faster** for prefill at batches 1/16, but used **2.81×** the native batch 16 prefill peak increment. Its in-place decoder had the lowest decode increment, while its decode latency was higher than the dense serial implementation. Sparsity therefore did not win every measured cost.

## Verification and interpretation

Independent verification checked **46 provider files** against the returned SHA-256 index, all 4 executed source files against the frozen launch payload, all 40 cell identities against the planned grid, all 200 raw recorded samples, and every reported median/peak/increment against those samples. Each standalone cell matches its entry in the aggregate results. CUDA parity checked dense outputs, final states and all five dense input gradients, plus the indexed specialization's three continuous gradients and in-place decode. Maximum recorded absolute errors were **1.56e-06** for outputs, **1.43e-06** for state, and **2.1e-05** for gradients. The executed elementwise tolerance was atol=rtol=5e-4.

The indexed arm excludes learning or computing routes. Its prefill includes sorting and three host-synchronizing validation checks; the in-place decoder has different validation overhead. All methods exclude query/key/value projections and model layers. Method order is fixed and the run uses one GPU and five repetitions per cell. These results characterize the exact FP32 reference implementations; they do not establish a fundamental architectural limit or an optimized-kernel ranking.

The next justified engineering step is to integrate the exact serial one-event update into a separately tested decoder and measure full-controller serving with unchanged weights. Efficient pair-free prefill remains unresolved. Any learned indexed variant still needs training and closed-loop task evidence before its operator timings can support an architectural claim. The separate 008 goal-use experiment addresses that behavioral failure; this 007 run cannot resolve it.

Machine-readable results: `GPU_VERIFIED_SUMMARY.json`. Reproduction of verification: `python cog_pair_free_007/review_20261203/verify_gpu_results.py` after restoring the complete provider output. Raw results remain under `cog_pair_free_007/remote_output/cog-pair-free-007/measurements/`.
