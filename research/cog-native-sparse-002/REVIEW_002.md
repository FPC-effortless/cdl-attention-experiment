# Independent review of sparse COG 002 evidence

Scope: read-only inspection of the development evaluator, fixed evaluation plan, development results, runtime/validation script and results, plus their adapter, serving and state-compaction dependencies. No experiments were rerun and no parameter updates were made for this review.

## Development diagnosis

The evaluator uses the same 192-row uint16 panel identified by SHA-256 `988970f0dd53bc8b4b80bc045d749d0e3f3a761e1c9dfa12aaa0acf1139a1d91`. Each row contains 129 tokens: the first 128 are inputs and the shifted 128 are targets. All 24,576 targets are scored with full-vocabulary cross-entropy and fresh state per row. Averaging equal-length row means is a correct token-weighted average. The copied manifest matches the checkpoint's recorded manifest identity. The current plan hash matches the one recorded in the results.

Every declared arm is reported, with identical original weights and fixed router seeds. The code contains no optimizer, backward call or calibration step. The baseline of **2.501708277 nats/target** matches the archived GPU-side development result to approximately 4.3e-9 and the archived CPU result within the declared 2e-5 tolerance.

| Zero-update arm | Nats/target |
|---|---:|
| Original dense | 2.501708 |
| Selected-softmax K=2 | 6.362633 |
| Selected-softmax K=5 | 3.603504 |
| Full-softmax K=2 | 7.008938 |
| Full-softmax K=5 | 3.810442 |

These results support the conclusion that **these specific untrained sparse conversions damage next-token prediction on this existing development panel**. They do not estimate the quality attainable after training sparse COG. Full-softmax router gradients being mathematically less degenerate does not imply better zero-update loss; here its loss is higher than selected-softmax at both K values.

No new development-to-training contamination is visible in the inspected evaluator. Nevertheless, this is previously used development data, not a fresh confirmation set; using these outcomes for later architecture selection consumes development information. Future quality claims require trained runs and an appropriate separate confirmation protocol. This review did not rebuild the original training stream to independently audit historical overlap exclusions.

Two metric labels matter: prediction agreement is agreement with the dense model's argmax, **not target accuracy**; mean squared FFN output norm is the mean squared L2 norm of the complete FFN output vector, **not per-coordinate variance**. Changes in this norm do not isolate a causal explanation for changes in loss. Evaluation elapsed times include diagnostic hooks and a second routing calculation, so they must not be used as serving timings.

## Runtime and memory claims

The separate timing script uses single-thread CPU FP32 execution, warmups and randomized mode order in each round. Serving prefill projects only the last token; the decode comparison uses matched one-token requests after a 128-token prefix. Compaction is applied to every arm in the main serving comparisons. The baseline and sparse model outputs are not equivalent, so faster sparse throughput is not a quality-matched model win.

The singleton-linear K=2 decode median is **2.090665 ms**, compared with **2.245859 ms** for the prior sparse dispatcher and **1.877653 ms** for original dense COG. Thus the implementation improves this sparse singleton path, but remains slower than dense COG. It should not be described as a general serving speedup or a production-capacity result.

The optimization runs only when the flattened input has one token row. Batch-8 decode, 128/512-token prefill and the batch-2 x 32 forward/backward probe fall back to the reference dispatcher. Their differing medians do not establish a causal benefit from singleton optimization. In particular, the training median difference between the two sparse labels is not a training-speed improvement attributable to this code change. Training probes exclude optimizer updates and data loading. CPU shared-host variation and the lack of GPU/production concurrency tests limit extrapolation.

The reported selected-weight temporaries are just that: **173,056 bytes per FFN at K=2** and **432,640 bytes at K=5** for the gathered weight matrices. They are additional transient allocation, not a complete peak-memory measurement or a persistent-state reduction. All original weights remain allocated.

One presentation trap remains in raw timing JSON: the generic `tokens_per_second` field for `compaction_only_after128` counts **compaction calls per second**, not generated tokens. Report its latency (0.007892 ms median) instead of treating that field as language-model throughput.

State-compaction evidence records twelve original-checkpoint cases, with exact state values, resumed logits, resumed states and serialized/restored continuation. For a one-sequence 128-token prefill, reachable carried-state backing storage falls from **40,992 to 8,736 bytes**. This is a valid storage-ownership repair under the stated conditions: the old backing allocation can be reclaimed only when other references are dropped; cloning temporarily holds both allocations; training autograd can retain other storage. It is neither model-capacity reduction nor a measured whole-process peak-memory reduction. The serving wrapper separately shows a small last-logit rounding difference from changing vocabulary projection batch shape; its state values remain exact.

## Review decision

The evidence supports publishing the state-storage repair, the checked singleton dispatch improvement relative to the prior sparse implementation, and the negative zero-update conversion result. It does not support claiming trained sparse language quality, a balanced router, improved batched/training execution from singleton dispatch, or a general sparse-Cog advantage over dense COG. Keep the routing-rule experiment separate from function-preserving implementation optimizations.

Parent follow-up: the compaction throughput field was renamed to compactions_per_second and each benchmark now declares its throughput unit. Raw timings and medians were not changed.
