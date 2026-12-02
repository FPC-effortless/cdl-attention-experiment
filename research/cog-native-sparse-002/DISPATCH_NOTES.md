# Native sparse COG singleton dispatch

`dispatch.py` changes execution of the existing sparse FFN only when the flattened input contains exactly one token. It changes neither the router nor its selected-softmax amplitudes. It preserves the 001 parameter and state-dict layouts. Dense, all-group, multi-token, batched decode and empty input paths fall back to the checked 001 implementation.

## Alternatives

Let the selected group set be `I`, `K=len(I)`, group hidden width `F=169`, and COG width `D=64`.

- `reference`: unchanged 001 dispatcher, which checks each of ten groups and gathers selected token rows.
- `singleton_bmm`: gather `W1[I]` and `W2[I]` once, compute the first projections with a K-way batched matrix multiplication, then GELU and K-way second projections. Weight and sum the K contributions.
- `singleton_linear`: gather the same weights, flatten the first K group projections into one `(K*F) x D` Linear operation, then GELU and K-way second projections. Weight and sum the K contributions.

Both singleton alternatives add the shared output bias exactly once. They retain `10*softmax(selected_scores)` and the source routing tie convention. Group output summation follows selected-score order instead of ascending group order, so floating-point roundoff differs slightly. This is not a change in the real-arithmetic function.

## API

```python
from dispatch import OptimizedGroupedCogFFN
ff = OptimizedGroupedCogFFN.from_sequential(
    source_ffn, groups=10, mode='routed', active_groups=2,
    router_seed=40040, dispatch='singleton_bmm')
```

`dispatch` is a settable configuration attribute and must accompany serialized model configuration. It is not a state-dict tensor. All state-dict parameters have the same names, shapes and meaning as the original grouped sparse module; strict loading between the implementations is supported.

## Correctness checks actually run

PyTorch 2.5.1+cpu, Python 3.12, CPU FP32/FP64. `test_dispatch.py` passed two unittest methods with 16 native-dimension gradient cases plus shape/mode/bias/state-dict checks. Native cases covered both dispatch alternatives, K=2 and K=5, one and 128 token rows, and forward/input/all-parameter gradients against the 001 reference. Selected indices and amplitudes matched exactly.

| Numeric type | Maximum output error | Maximum input-gradient error | Maximum parameter-gradient error |
|---|---:|---:|---:|
| FP32 | 4.77e-7 | 4.77e-7 | 3.81e-6 |
| FP64 | 8.88e-16 | 1.11e-15 | 1.07e-14 |

Additional checks covered bias-free FFNs, tanh-approximate GELU, ordinary dense/all-group modes, one-dimensional input, multiple leading singleton dimensions, empty rows and strict state-dict loading.

## Allocation and scope limitations

The first and second selected weights are gathered into temporary tensors. At native dimensions these two buffers alone contain `2*K*169*64` values: **173,056 bytes at K=2** or **432,640 bytes at K=5**, in FP32, per FFN invocation. Selected biases add another 1,352 or 3,380 bytes when present. Activations, contributions, routing tensors and allocator overhead are additional. These are analytical sizes of explicit tensors, not a measured process peak.

The reference path takes group-weight views without these selected-weight copies. Therefore removing Python group dispatch may exchange overhead for memory copies. Neither latency nor peak-memory improvement is assumed. No weight cache is introduced, and no group weights are expanded per token during prefill because all multi-token calls use the checked fallback.

This pass did not invoke `torch.compile`, install/build kernels, run a language-quality fit or benchmark performance. The parent comparison measures timing separately to avoid concurrent CPU load. Accelerator correctness, mixed precision, compilation and optimized kernels remain untested here.
