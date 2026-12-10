# COG-STRUCTURE-002 — hierarchical runtime

Extends STRUCTURE-001 at `82e7bf7f5f2499713e19c5015ea49fc1a8db7e1b`, retaining its source and measurements unchanged. Implements the PR #173 runtime follow-up. No trained checkpoint or semantic dataset is used: these are numerical and systems gates only.

## Implementation

`runtime.py` computes local affine prefixes across every 64-token chunk together, scans the terminal chunk maps, then applies each incoming state to its local prefix. Identity padding covers partial chunks. The single-token path directly applies the recurrence. All products use real arithmetic, no cumulative-product division, and FP32 accumulation for half precision inputs. Float64 is retained for numerical tests. Native scalar, rotation, and anisotropic controls use the same hierarchy. Training slot scans also use that hierarchy for every optimized arm. No change to parameters, writer, reader, output or mathematical recurrence is intended.

The custom backward computes reverse affine state adjoints. Terminal-state losses flow through the returned last-state clone into the same gradient tensor. Retention, theta and innovation are constructed outside the custom Function, so autograd includes their shared-feature dependencies. The Function saves A, states and initial state, instead of the full prefix construction graph. It supports first derivatives only (`once_differentiable`); higher derivatives are intentionally unsupported. The autograd hierarchy remains available with `reverse=False` as a reference. `--compile` applies torch.compile equally to the optimized scalar and pair wrappers, including backward; eager references remain uncompiled and are labeled separately. This is compiler fusion, not a handwritten Triton kernel.

## Verification and benchmark

```
python research/cog-structure-002/test_runtime.py
COG_TEST_DEVICE=cuda python research/cog-structure-002/test_runtime.py
python research/cog-structure-002/benchmark.py --device cuda --profile --output gpu_eager.json
python research/cog-structure-002/benchmark.py --device cuda --compile --output gpu_compiled.json
```

Six CPU test cases passed before publishing: serial output/all-input-gradient parity (including terminal loss), finite-difference gradcheck, arbitrary partitions/zero-angle/nonzero-state, full small-model gradient and SGD-step comparison plus restore/causality, full 17M forward comparison, and 16,385-step FP32/BF16/FP16 stability/gradient checks. Small-model tests are numerical engineering gates, not a substitute for real-data training. GPU verification and results will be recorded separately after execution.

Benchmark: untrained 17M all-H core, identical seeded inputs and initialization, gain 0.2 in active geometric arms, highest FP32 matmul precision, seeded randomized arm order within each shape, first-call time reported separately from two additional warmups and repeated synchronized calls. Measures prefill, carried single-token decode, and SGD forward/backward/update time. Timing targets are synthetic IDs used only to exercise kernels, not learning scores. Profiled step is separate from timing. JSON includes raw samples, p50/p95, peak CUDA memory, parameter counts, source hashes and failures. p95 from 11 calls is coarse. Compile first-call time includes execution and is not a pure compilation estimate.

Default bounded admission screen is B1, 128/1024 bytes. Use `--batches 1 4 32 --lengths 128 1024 4096 16384` for the broader matrix after initial admission, with OOM/failure recorded rather than silently omitted. No 5% gate is asserted before new results. CPU timing cannot qualify GPU or semantic performance.
