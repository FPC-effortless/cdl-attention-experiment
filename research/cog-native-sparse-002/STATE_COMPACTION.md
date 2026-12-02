# Native COG carried-state storage repair

`compact_state` is independent of FFN routing and dispatch. It changes ownership of tensor storage at the serving handoff; it does not change any recurrence, allocated state dimension, tensor value, model weight, or token output.

The original fast scan returns its final state as a view into the final scan chunk. Each of two layers logically carries 64 FP32 values, but a terminal view can retain 64 timesteps of backing storage. At batch size one, this produces 40,992 reachable backing bytes after a 128-token prefill, although the state logically contains only 8,736 bytes.

For this audited two-layer build, batch size \(B\), and final fast-scan chunk length \(c=1+((T-1)\bmod64)\):

\[
\text{logical state bytes}=8736B,\qquad
\text{original reachable backing bytes}=8736B+512B(c-1).
\]

Compaction clones only tensors whose backing storage exceeds their logical byte count, using a contiguous clone. Tight tensors are returned unchanged. The resulting reachable state backing storage is \(8736B\), including the source model's existing padded slot allocation and four int64 local-history IDs per sequence. Removing slot padding is not part of this repair.

## Checked results

The exact recovered seed-8242 language-family checkpoint was verified by SHA-256 and loaded with `weights_only=True`. All 12 combinations of batch sizes one and three and prefill lengths 1, 32, 64, 65, 128 and 137 passed. Original and compact state values, three-token continuation logits and continuation state were bitwise equal, including continuation from a serialized/restored compact state.

Batch-one examples:

| Prefill length | Original backing bytes | Compact backing bytes | Original serialized bytes | Compact serialized bytes |
|---|---:|---:|---:|---:|
| 1 | 8,736 | 8,736 | 10,636 | 10,636 |
| 32 | 24,608 | 8,736 | 26,508 | 10,636 |
| 64 | 40,992 | 8,736 | 42,892 | 10,636 |
| 65 | 8,736 | 8,736 | 10,636 | 10,636 |
| 128 | 40,992 | 8,736 | 42,892 | 10,636 |
| 137 | 12,832 | 8,736 | 14,732 | 10,636 |

Serialized sizes use this installed PyTorch 2.5.1+cpu serializer and include container overhead; they are not a portable format-size guarantee. The complete receipts are in `state_compaction_results.json` and `state_compaction_checks.log`.

A separate strided-view check verified exact values, dtype, device, standard list/tuple structure, reuse of already-tight tensors, memoization of repeated references to the same Tensor object, empty-view compaction and bitwise-equal autograd gradients. Cloning does not detach the graph.

## Limits

- These are bytes reachable through the returned state tensors, not process peak memory or GPU allocator reservation. The old backing allocation remains live while another reference to it exists.
- During the clone, the old and new allocations coexist. The caller must replace/discard the superseded state to realize the steady retained-storage saving.
- Training graphs may retain source activations independently. Preserving autograd does not make this a BPTT activation-memory optimization.
- After a single-token decode the source scan already returns a one-timestep allocation. The observed reduction principally concerns prefill/chunked handoffs and persistence; it is not a universal reduction at every decode step.
- Distinct overlapping views are not guaranteed to keep alias relationships. Native COG's state update does not require such relationships; this function is not a generic alias-preserving tensor serializer.
- No timing, training, quality, optimizer, padding-removal or state-quantization claim is made by these checks. Parent benchmarks measure handoff cost independently.
