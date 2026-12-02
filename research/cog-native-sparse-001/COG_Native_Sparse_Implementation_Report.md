# COG native sparsity: implementation, mathematics and observed limits

**Outcome:** the first native sparse operation is implemented and independently checked against the recovered COG-040 language-family checkpoint. It partitions the existing FFNs and physically skips unselected token/group projections. It reduces measured FFN saved-for-backward storage and improves one longer-prefill CPU workload. It is slower for short prompts, single-token decoding and the measured full forward/backward workload. It retains all weights and the original recurrent-state allocation. Sparse quality is untested; direct conversion materially changes logits.

This is a native COG change. The two HH blocks, local frontend, fast recurrence, direct slots, associative delta update and tied vocabulary projection are retained. There are no inserted transformer, Mamba or BDH sequence blocks. The desired expressiveness and retrieval qualities remain research objectives; correct sparse execution does not establish them.

## 1. Exact operation changed

For the existing input \(z=\operatorname{LN}(h)\), hidden width 1,690 and width 64:

\[
F(z)=W_2\operatorname{GELU}(W_1z+b_1)+b_2.
\]

Partition the hidden coordinates into ten disjoint groups of 169:

\[
f_g(z)=W_{2,g}\operatorname{GELU}(W_{1,g}z+b_{1,g}),\qquad
F(z)=b_2+\sum_{g=1}^{10}f_g(z).
\]

This decomposition is algebraically exact. `all_groups` computes the sum with unit coefficients and adds the output bias once. Its floating-point summation order differs from the original GEMM. `dense` reconstructs the original two matrix operations. Both bypass the router entirely.

The selective mode computes:

\[
\ell=W_Rz+b_R,\quad I(z)=\operatorname{TopK}(\ell),\quad
a_g=10\frac{e^{\ell_g}}{\sum_{j\in I(z)}e^{\ell_j}},\quad
F_K(z)=b_2+\sum_{g\in I(z)}a_g f_g(z).
\]

Selection occurs before the group projections. The implementation gathers the selected token rows for each group, runs only that group's two linear projections, and accumulates its contributions. It does not evaluate the full hidden layer and mask afterward. Independent tracing verified that six input tokens at K=2 execute twelve token/group rows in each projection. Group weights are not duplicated per token.

This selected-softmax amplitude rule is an explicit experimental choice, not a proven optimum. At uniform selected logits, each selected contribution receives gain \(10/K\). Nonuniform logits with K=10 generally do not recover the source FFN; compatibility requires the separate unit-weight path.

## 2. Mathematical weaknesses exposed

**Hard selection can starve groups.** Within a region of fixed top-K support, let \(c_g=(\partial L/\partial F_K)^T f_g\) and \(p_g=a_g/10\). Then:

\[
\frac{\partial L}{\partial\ell_i}
=10p_i\left(c_i-\sum_{j\in I}p_jc_j\right),\quad i\in I;
\qquad \frac{\partial L}{\partial\ell_i}=0,\quad i\notin I.
\]

The selected amplitudes are differentiable. Discrete group identities are not, and the selected-only softmax gives no direct task gradient to unselected logits for that token. Shared parameter updates can still change future selections. K=1 makes the selected coefficient constant and is rejected. K>=2 avoids that particular degeneracy but does not guarantee useful exploration or balanced learning.

On the 137-token deterministic checkpoint fixture, the two most-used groups received 86.13% and 84.67% of selections in the two top-2 layers. Three groups in layer one and two in layer two received no selections. This is an observation about the untrained router on one synthetic fixture, not a measured trained collapse rate. Tiny random router weights do not ensure balanced usage.

**Constant coefficient sum does not preserve outputs or variance.** The coefficients sum to ten, but selected contributions differ. Under the illustrative assumptions of independent zero-mean group outputs with equal variance \(\sigma^2\), the dense sum has variance \(10\sigma^2\); a uniform selected sum has variance \(100\sigma^2/K\). The ratio is \(10/K\), or five at K=2. The real trained groups need not satisfy these assumptions; residual scale and quality must be measured. No quality-preserving conversion is claimed.

**Less arithmetic can take longer.** For one token, the original FFN uses one large projection pair. The selective implementation adds routing, stable sorting, ten group checks, dynamic gathers and accumulation. Those costs are material at width 64. The Python path is a correctness implementation, not an optimized sparse kernel. Dynamic `nonzero` dispatch can also synchronize accelerators; CUDA was not tested.

**Sparse activity is not sparse allocation.** All group weights remain resident. Grouped parameter gradients are dense tensors; AdamW moments would also be dense. The router adds 650 parameters per layer, or 1,300 total. Allocated model parameters rise from 3,745,866 to 3,747,166. No weights, direct slots or associative memory coordinates are pruned.

## 3. Correctness evidence

The implementation used PyTorch 2.5.1+cpu. The recovered seed-8242 checkpoint was trained with PyTorch 2.11.0+cu130 on a Tesla T4. Its source hashes and checkpoint SHA-256 are verified before loading. This is the recovered TinyStories language-family build, not an assumption that every artifact called COG-040 is identical.

The independent suite passed 11 unittest methods with 82 recorded checks. It covers original-vs-grouped outputs and input/weight gradients at native dimensions in FP32 and FP64; an independent masked-dense routed oracle; router finite differences away from selection boundaries; copied storage; output bias; actual selected execution; arbitrary leading dimensions; empty inputs; serialization; deterministic ties; and router bypass. Maximum recorded FP32 discrepancy was 4.77e-7; router finite-difference error was 3.85e-11.

Actual checkpoint checks used 137 deterministic synthetic vocabulary IDs, with boundaries spanning the source scan chunk sizes, plus a 17-token backbone gradient fixture. They are implementation checks, not language evaluations.

| Mode | Maximum logit difference from original | Maximum streamed/save-restored logit error |
|---|---:|---:|
| Original | 0 | 1.05e-5 |
| Grouped dense | 0 | 1.05e-5 |
| Unit-weight all groups | 1.14e-5 | 1.14e-5 |
| Routed top-2 | **18.66** | 2.19e-5 |
| Routed top-5 | **9.25** | 1.67e-5 |

Dense conversion's checked backbone gradients matched exactly. All-group gradients passed declared FP32 tolerances, with maximum absolute difference 4.27e-4 on the fixed hidden objective. Sparse router gradients were finite and nonzero in both layers.

The initial assertion that future-token perturbations produce exactly zero prefix difference failed for sparse2 at 3.81e-6. Changing a suffix changes the token batches sent to each group's GEMM, allowing rounding-order differences despite token-local FFN dependence. The retained failure log records this. FP64 repeated the sparse causality checks with errors 1.58e-14 and 7.99e-15; the final FP32 bound was 3e-5. No causal architectural dependency was added or repaired.

The large original-vs-sparse logit differences establish that selective conversion is not function preserving. They do not quantify loss, comprehension, retrieval or generation quality.

## 4. Runtime measurements

Single-thread CPU FP32 eager execution on an AMD EPYC 9V74 host. Mode order was randomized within each timing round; five warmups preceded measurement. There were 31 rounds for most workloads, 61 for decode/head projection and 21 for full forward/backward. All raw samples are in `cpu_benchmark.json`. These are local engineering timings, not production capacity or cross-hardware claims.

Serving prefill runs the full backbone over the prompt and projects only the final hidden vector into the vocabulary. Separately recorded all-logits prefill is useful for scoring and is not substituted for this serving workload. Decode measures one token after a 128-token carried state. Training runtime includes full-vocabulary cross-entropy and backward, but excludes optimizer update and data loading. No weights were updated.

| Workload | Original | Top-2 | Top-5 | Top-2 latency change |
|---|---:|---:|---:|---:|
| Serving prefill, 32 tokens | 2.989 ms | 3.518 ms | 3.905 ms | +17.7% |
| Serving prefill, 128 tokens | 5.361 ms | 5.453 ms | 6.119 ms | +1.7% |
| Serving prefill, 512 tokens | 16.472 ms | 12.773 ms | 15.477 ms | **-22.5%** |
| Decode, one token after 128 | 1.984 ms | 2.271 ms | 2.654 ms | **+14.4%** |
| Full forward/backward, batch 2 x 32 | 48.789 ms | 50.759 ms | 52.746 ms | **+4.0%** |
| One FFN forward, 1,024 token rows | 6.922 ms | 2.853 ms | 5.024 ms | -58.8% |

The long-prefill improvement is workload specific. At shorter prefill and decode the dispatcher costs more than the work it skips. At 1,024 rows the isolated FFN is 2.43x as fast, which must not be reported as a whole-model speedup.

The original two FFNs cost 432,640 major MACs/token; top-2 FFNs plus routers cost 87,808. The full vocabulary projection costs another 3,216,448 MACs each time it is evaluated. The operation-count reduction and measured latency are different quantities. Intermediate states, nonlinearities, memory operators and dispatch costs remain outside this partial MAC subtotal.

## 5. Memory measurements

The measured metric below is **unique tensor backing storage retained by autograd saves at the end of one FFN forward**, excluding parameter and input storages. It is not whole-model peak memory, allocator reservation or process RSS. Inputs are matched synthetic LayerNorm-scaled tensors; source weights come from checkpoint block zero.

| Mode | 128 token rows | 1,024 token rows | Change versus original |
|---|---:|---:|---:|
| Original | 1,730,560 B | 13,844,480 B | — |
| Grouped dense | 2,163,200 B | 14,277,120 B | Additional output-weight layout copy |
| All groups | 1,730,560 B | 13,844,480 B | No reduction |
| Top-2 | 564,224 B | 4,513,792 B | **67.4% less** |
| Top-5 | 1,387,520 B | 11,100,160 B | **19.8% less** |

Routing indices, gathered inputs, coefficients and weighted contributions consume memory, so an 80% reduction in executed hidden groups does not give an 80% saved-tensor reduction. The compatibility-only dense mode reconstructs the output weight in a contiguous layout; autograd retains the additional 432,640-byte copy. Keep the original dense module as the production baseline.

For one FFN, parameter and allocated gradient bytes each rise from 872,296 to 874,896 in routed mode. Two FP32 AdamW moments would require twice the parameter bytes; these moment counts were calculated, not measured allocations. Full-model training peak was not measured.

All modes carry **8,736 logical bytes per sequence** in FP32, including four int64 local-history IDs. Actual unique backing storage after a 128-token prefill was **40,992 bytes**, because the original fast-state view retains its last scan chunk. After the 137-token fixture it was 12,832 bytes. This allocation remains bounded by the source chunk size, but logical element counts understate it. FFN sparsification neither fixes that view retention nor removes the existing slot padding. Cloning terminal views and compacting the padding are separate changes requiring their own checks.

## 6. Decision and next research gate

Retain this implementation as the checked sparse execution reference. Do not replace the trained COG checkpoint or claim an architecture win from it. The evidence supports reduced FFN saved-for-backward storage and one longer-prefill runtime benefit; it also supports decode and training-throughput regressions in the current implementation.

The next native COG work should resolve three independent questions:

1. **Route learning and quality:** can the existing FFN groups learn useful selective execution without starvation or unstable residual scaling? Compare dense, K=5 and K=2 with matched parameter/exposure accounting, the same tokenizer and ordered training targets, multiple seeds, held-out language and retrieval panels. Record dense-to-sparse continuation separately from from-scratch fits; preserve the historical 115,576,832-target exposure as an explicit reference budget rather than calling a short adapter fit equivalent.
2. **Execution:** can grouping/dispatch be implemented so decode and training benefit, rather than only larger token batches? Measure prefill by prompt length, decode by request batch, full training steps and peak memory on the intended hardware. The Python dispatcher is not the final kernel.
3. **Memory and expressiveness:** remove verified retained-storage waste independently, then audit selective access and interference in COG's existing 24x32 associative state. FFN conditional computation does not by itself repair content retrieval, long-range binding or relational expressiveness. The proposed sparse memory-coordinate and contextual-routing changes remain separate unimplemented candidates.

The bounded-state requirement still holds. Sparse execution alone has not established the transformer's retrieval/expressiveness qualities or BDH-like learned sparse organization. Those require direct evaluations. No new scientific fits, optimizer updates, GPU jobs or deployment occurred in this implementation pass.

## Evidence identity

- Checkpoint: `cog-8242.resume.pt`, SHA-256 `54f5195d2f7f9b09055810f10a1f4eb1e2d81ce983939ec1bccb0963093305e9`.
- Original backbone: `eaf5ae7973957bc68330fe754a8aa6cdb1199189413fee6995aa749f809e75c8`.
- Language-family factory: `20782865cf7b591f2a5bf5f55f9775d27c8543a8348dd35f6d9a31919a1622a0`.
- Checkpoint exposure: 115,576,832 prediction targets, 28,217 steps, seed 8242. These are inherited provenance, not new training.
- Original [replication archive](https://chatgpt.com/library?file_id=libfile_fde3_f-44ae7868cd708191b05e8311d3dd496f_d6ad6c4f86c88191a55fed20a976a353&account_id=personal).
- Exact scripts, raw measurements, independent review, original failure log and source hashes accompany this report.
