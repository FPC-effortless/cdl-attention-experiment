# Native COG sparse 002: exact state-storage repair, dispatch progress, and language-loss diagnosis

**Decision:** enable compact ownership of carried state at the serving handoff. Keep the faster singleton dispatcher as an optional implementation of the existing sparse function. Do not replace trained dense COG with either untrained sparse routing rule: both damage development loss substantially. This pass made no optimizer updates and added no other sequence-model architecture.

The work preserves COG's native local frontend, two HH blocks, fast recurrence, direct slots and associative delta-rule memory. The conditional FFN paths are still experiments within those existing blocks. No stronger relational expressiveness or retrieval capability is established by these changes.

## 1. A state-memory fault with an exact repair

The original scan returns the terminal fast-state vector as a view into the final scan chunk. Only the terminal vector is needed for continuation, but that view keeps the whole chunk's backing allocation reachable. For this FP32, two-block build, let B be batch size and c be the final chunk length, from 1 to 64. For the measured source state layout:

\[
M_{\rm old}=B(8224+512c)\text{ bytes},\qquad
M_{\rm compact}=B(8224+512)=8736B\text{ bytes}.
\]

The 8,224-byte fixed part comprises the two padded 32x32 memory tensors and four int64 local-history IDs; the terminal fast vectors use 512 bytes. The repair copies only tensor views whose backing storage exceeds their logical size. It changes ownership, not the recurrent update, state values, dtype or logical capacity.

| Batch one after 128-token prefill | Original | Compacted |
|---|---:|---:|
| Logical state | 8,736 B | 8,736 B |
| Reachable state backing storage | 40,992 B | **8,736 B** |
| `torch.save` state payload | 42,892 B | **10,636 B** |

This is a **78.69% reduction in reachable state backing storage** and a 75.20% reduction in this serialized payload. All 12 checkpoint cases—batch 1/3, lengths 1/32/64/65/128/137—preserved state values, resumed logits and save/restore behavior bitwise. A separate autograd check preserved gradients. The state operation does not detach tensors or truncate history.

Measured compaction itself took 0.0079 ms median on the local single-thread CPU. Original 128-token serving prefill measured 5.066 ms without compaction and 5.077 ms with compaction. `serving.advance` now compacts by default and projects only the final prompt token into the vocabulary. That last-token projection can have ordinary GEMM rounding differences from projecting all positions at once; the checked maximum was 5.96e-6, distinct from the bitwise state-compaction equality.

This improves prefill handoffs, saved sessions and paused chunk boundaries. Single-token decode already produces tight state storage, so the 78.69% figure does not apply to every decode step. Both old and new allocations exist during copying; old references must be discarded. Autograd graphs can retain upstream storage during training. No process peak-memory or training-activation reduction is claimed. The existing padded state layout remains unchanged.

## 2. Dispatch is faster, but sparse decode still loses to dense

Two implementations replace the Python group loop when exactly one flattened token row is present. They gather only the selected group's existing weights, compute the same projections with batched matrix multiplication or one packed first projection, then perform the same weighted sum and shared bias. Routing, coefficients, parameters and state-dict layout are unchanged.

The optimized paths never expand weights per token during prefill: all multi-token calls use the previous dispatcher. This restriction also means batched decode and ordinary multi-token training receive no structural dispatch improvement.

Single-thread FP32 CPU medians, measured with randomized mode order after all other computation completed:

| One-token workload | Dense COG | Previous top-2 | Packed-linear top-2 |
|---|---:|---:|---:|
| One FFN | 0.0529 ms | 0.1956 ms | **0.1310 ms** |
| Whole-model decode, compact handoff | **1.8777 ms** | 2.2459 ms | **2.0907 ms** |

The optimized top-2 decoder is 6.91% lower latency than the previous sparse dispatcher, but remains **11.34% slower than dense** in this run. Top-5 similarly falls from 2.6268 to 2.2166 ms and remains slower than dense. These local CPU measurements do not predict GPU or production concurrency performance.

The optimization has a memory cost: selected-weight temporaries alone are **173,056 bytes per FFN at K=2**, or **432,640 bytes at K=5**, plus bias/activation buffers. These are temporary copies, not persistent weights or session state. This pass did not measure whole-process peak allocation.

The same run measured 512-token serving prefill at 15.271 ms for dense and 12.043 ms for the reference top-2 sparse path. The optimized dispatcher does not execute on that multi-token path, so its small timing differences there must not be interpreted as a new improvement. At batch-eight decode, dense measured 4.267 ms and top-2 reference 4.418 ms; the singleton optimization is inactive.

Full forward/backward at batch 2x32 measured 48.022 ms dense, 50.870 ms top-2 reference, and 49.332 ms top-2 packed-linear configuration. The latter still uses the same multi-token fallback. The noisy difference between sparse configurations is **not evidence of a training optimization**. Optimizer updates and data loading are excluded from these runtime probes.

Dispatch tests covered native dimensions, FP32/FP64, K=2/5, singleton/prefill inputs, parameters, input gradients, biases and serialization. Maximum FP32 parameter-gradient discrepancy was 3.81e-6. A separate 64-step checkpoint decode comparison passed; the largest logit difference among optimized variants was 3.81e-5. These are floating-point-equivalent implementations, not claims of bitwise sparse-dispatch equality.

## 3. Real language data makes the conversion damage explicit

The original development array was recovered locally and matched to the checkpoint manifest by SHA-256. It contains 192 windows and 24,576 next-token targets. A fixed five-arm evaluation plan was saved before scoring. Every arm uses the same checkpoint weights and fixed router seeds, with **zero parameter updates**. All results, per-window losses and routing diagnostics are retained.

| Conversion | Development loss, nats/token | Perplexity | Top-1 agreement with original |
|---|---:|---:|---:|
| Original dense | **2.501708** | **12.203** | 100.00% |
| Selected-softmax, top-2 | 6.362633 | 579.771 | 11.92% |
| Selected-softmax, top-5 | 3.603504 | 36.727 | 44.95% |
| Full-softmax, top-2 | 7.008938 | 1,106.479 | 13.87% |
| Full-softmax, top-5 | 3.810442 | 45.170 | 42.36% |

Lower loss is better. The original reproduces the archived CPU result within 1.02e-5 nats/target and closely matches the archived GPU result. The development panel was previously used; it is not a fresh confirmation set and was not used for fitting in this pass. Prediction agreement is agreement with the original model, not target accuracy.

The results reject treating these zero-update conversions as quality-preserving deployment changes. They do **not** establish what native sparse COG could learn when trained properly. Increasing the number of executed groups reduces damage in these fixed arms, but none matches dense quality.

The original first-layer mean squared FFN output norm was 325.34. Selected top-2 raised it to 794.07, while full-softmax top-2 lowered it to 35.05. These measured scale changes support treating amplitude choice as a substantive model change. Later-layer input distributions also change, so its norm differences cannot be attributed to local gain alone.

The broader real-language panel also refines the earlier synthetic routing diagnosis: all ten groups were selected at least once. First-layer top-2 counts ranged from 179 to 12,118 out of 49,152 assignments, still strongly imbalanced; the small synthetic fixture's zero counts were not a universal dead-group finding. Full-softmax leaves first-layer top-K identities unchanged because it changes normalization, not score ordering.

## 4. A gradient improvement is not a learning solution

Write \(I\) for the selected groups, \(f_i\) for a group output and \(p=\operatorname{softmax}(\ell)\) over all ten scores. The full-softmax alternative uses \(a_i=10p_i\) only for \(i\in I\); it still executes only selected FFN groups. For fixed top-K support, define \(c_i=(\partial L/\partial F)^Tf_i\) and \(C=\sum_{i\in I}p_ic_i\). Then:

\[
\frac{\partial L}{\partial\ell_j}
=10p_j\left(\mathbf 1_{j\in I}c_j-C\right).
\]

Unlike selected-only normalization, this gives unselected **scores** a gradient and avoids the selected-softmax top-1 constant-amplitude degeneracy. It does not supply task credit based on the uncomputed group's own output; its private FFN weights still receive no gradient for that token. Hard top-K identity changes remain nondifferentiable. The integrated wrapper retains K>=2; K=1 was checked only for the standalone routing function.

The opt-in balancing statistic \(10\sum_g\bar p_g^2-1\) balances average soft probabilities, not hard group counts. A verified counterexample has nine tokens with probabilities (0.51,0.49) and one with (0.41,0.59): average probabilities are perfectly balanced and the auxiliary gradient is zero, yet hard selections are 9:1. This is a precise reason not to advertise that loss as a collapse fix. It was not enabled during the language evaluation.

Eight routing tests verified the analytic derivatives, finite differences, selected-rule compatibility, full-softmax top-1 behavior, zero unselected group-output credit and balancing counterexamples. Finite-difference discrepancy was at most 2.93e-10. These checks validate the mathematics implemented; the language results show that this gradient property alone does not preserve the existing model's behavior.

## 5. What advances, and what remains unresolved

- **Advance the exact state-storage repair:** enabled by default in the new serving wrapper; it preserves model information and checked continuation behavior.
- **Retain the singleton optimization as an optional sparse dispatcher:** it reduces overhead but adds temporary weight copies and still loses to dense decode.
- **Keep dense COG as the trained quality reference:** neither sparse coefficient rule passes zero-update conversion quality. No sparse checkpoint was promoted.
- **Require a proper sparse training comparison next:** recover or rebuild the pinned 924,588,878-byte training tape; it was not present in the inspected workspaces. Preserve equal exposure, tokenizer, data order, multiple seeds and dense controls. Do not turn the development set into router-training data. A continuous dense-to-sparse warmup is documented as a proposal; it spends dense compute until the sparse endpoint and has not been trained here.

Native sparse COG remains a valid research question, with two distinct unresolved problems: learning which existing computations can be skipped, and executing that choice efficiently on the intended hardware. FFN sparsity alone does not resolve the associative-memory interference or relational expressiveness questions. This implementation retains those questions rather than claiming the desired SSM/transformer/BDH qualities have already been achieved.

## Reproduction and provenance

The package includes exact scripts, the fixed evaluation plan, development data/manifest, raw timings, gradients and state checks. The source checkpoint hash remains `54f5195d2f7f9b09055810f10a1f4eb1e2d81ce983939ec1bccb0963093305e9`; it is not modified. Original source files and the 001 implementation are preserved. Tests and timings used PyTorch 2.5.1+cpu; the checkpoint's recorded training environment was PyTorch 2.11.0+cu130 on a T4. No GPU job, compiled kernel, model fit, optimizer update, deployment or merge occurred.
