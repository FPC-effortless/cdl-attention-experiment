# Implementation analysis and falsifiers

## Exact model under investigation

The headline in PR 160 concerns the trained `liquid` arm, not all COG variants. Its Nano configuration has width 96, twelve layers, vocabulary 4096, kernel 7, four query heads, two KV heads and local window 256. The schedule `CCMSCMCSCMCS` contains six convolutions, three COG memories and three sliding-attention blocks. The original parameters and trained states are reused unchanged.

The parent report measured 4.109 ms/token for this model versus 1.481 ms/token for the GRU control at a 1024-token prompt. Those are historical pooled medians. Any optimization ratio in this follow-up must compare freshly measured models on the same host.

## Why logical state and backing allocation diverge

A tensor view stores shape/stride/offset metadata pointing to a backing allocation. Small visible shape does not imply small retained storage. PyTorch 2.10 documents that [`Tensor.contiguous`](https://docs.pytorch.org/docs/2.10/generated/torch.Tensor.contiguous.html) returns the original tensor when it already has the requested memory format.

For the original convolution, the complete concatenated prompt buffer has shape `[B, T+6, 96]`. The cache view `z[:, -6:]` has shape `[B, 6, 96]`. At B=1, that tail can be contiguous despite retaining the full buffer. Its logical bytes are 2304, while at T=1024 its backing allocation is 395520 bytes. Six such layers retain 2,317.5 KiB instead of 13.5 KiB.

The affine scan processes blocks of up to 64 positions and returns the final position as `s=y[:, -1]`. The temporal and typed-slot states can therefore retain all 64 positions of the final block. At T divisible by64, the three memory modules together retain 122.25 KiB for 4.125 KiB of logical state. The delta matrix itself is already bounded and compact in this case.

At T=1024 the three sliding-attention caches retain 286.875 KiB, equal to their logical size. The total original state retains 2,726.625 KiB for 304.5 KiB of logical tensors. An explicit `compact_clone` gives each tensor leaf an allocation matching its visible data. The acceptance check counts allocations with the unchanged `storage_stats`; shape inspection alone is insufficient.

After one original decode, the convolution buffers cover only seven positions and scan outputs only one. Retained storage therefore already falls to 306.75 KiB. The remaining 2.25 KiB of excess is one unused position per convolution layer. This is why prompt compaction alone is not a sufficient explanation for sustained decode latency.

## One-token affine scan

The reference scan starts with `C=(1-a)*z`, combines prefixes only while the block length exceeds the current stride, and reads `y=A*state+C`. With length 1, no prefix-combination iteration occurs. The specialized path evaluates the same operations and ordering:

\[
C=(1-a)z,\qquad y=a s+C,\qquad s'=y.
\]

It removes split/list/concatenation machinery. It does not change the retention coefficient, state contents or recurrence. Randomized B=1/2 operator tests require exact equality, and trained continuation is compared separately.

## One-token delta update

The original blockwise delta algorithm constructs a strictly lower triangular system and calls `solve_triangular(..., unitriangular=True)`. For a 1×1 system, the implicit diagonal is 1 and there are no off-diagonal elements; consequently the solve returns its right-hand side. This follows directly from the documented [unit-triangular solve semantics](https://docs.pytorch.org/docs/2.10/generated/torch.linalg.solve_triangular.html).

With row key/query `k,q`, payload `v`, scalar gate `g` and old matrix `S`, the specialization computes:

\[
u=g(v-kS),\qquad y=qS+(qk^\mathsf{T})u,\qquad S'=S+k^\mathsf{T}u.
\]

It intentionally does **not** replace the read by `q @ S_new`, despite the real-arithmetic identity. That reassociation could alter FP32 rounding. The original FP32 casts, disabled autocast scope, old-state read and multiplication order are retained. Routing still uses the original softmax/hard selection; an argmax-only shortcut could change a rounded tie.

## One-token convolution

With exactly one new token, each depthwise filter consumes its six cached values and the current value. The new path multiplies that seven-element window by the existing per-channel weights and reduces over the kernel dimension. It skips the general convolution backend while retaining the same input projection, gating and output projection.

The direct reduction may round differently from the backend convolution. It therefore requires the original absolute 2e-4 logit gate and trained continuation checks; it is never labeled bit-exact. Full/multi-token convolution stays on the original path.

## Isolation and supported use

`make_variant` deep-copies an authenticated, loaded original `Model`. Class changes affect only that copy; the baseline's classes and module-level functions stay untouched. The copies retain identical state_dict keys and parameter values. There is no packed-weight cache that could become stale after loading.

The runtime rejects training mode, enabled gradients, non-CPU execution, non-FP32 weights and CPU autocast. This makes the tested contract explicit and prevents `compact_clone` from silently detaching a training graph. Original training code remains available unchanged.

All returned states are compacted inside the candidate's measured forward call. This conservative implementation copies already compact attention state too. The compact-only ablation exposes that cost. Selective copying, fused projections, optimized attention dispatch or production kernels are possible follow-up work, not measured changes in this campaign.

## Acceptance and interpretation

An implementation is disqualified if it fails the original checkpoint gates, optimized-versus-original continuation, fixed tolerance, exact compaction-only values, greedy token agreement, restoration or state-ownership checks. Failures remain visible. Timings must contain all matched blocks and retain original input hashes and raw per-token measurements.

Even perfect compaction leaves 304.5 KiB at long prompts, versus 4.5 KiB for GRU:67.67 times as much state. About 94.2% of compact COG state is local-attention KV. Closing that architectural gap would require changes beyond this semantics-preserving inference implementation.

Storage improvement does not establish process-RSS, allocator-reservation, energy or GPU improvements. The CPU timing experiment also does not establish better language quality, long-context retrieval, training speed or performance of other COG variants.
