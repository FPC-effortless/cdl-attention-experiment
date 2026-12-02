# COG native sparse design — corrected research direction

Version 0.2, 1 December 2026. Status: mathematical specification and operation accounting, not an implemented or trained sparse model.

## Correction and controlling requirement

The user requested that COG itself become sparse, highly expressive and memory efficient, with desirable qualities associated with SSMs, Transformers and Pathway BDH. The previous recommendation incorrectly converted those qualities into a hybrid architecture.

That recommendation is withdrawn. This document supersedes the previous hybrid design. It starts again from COG-040's own implementation rather than removing attention from, or renaming, the previous proposed mixture. The earlier 280 KiB state, approximately 16.8M major parameters, and 5.63% decode-MAC reduction belong to that withdrawn proposal and do not describe this work.

The required architecture is COG-derived throughout. Transformer, Mamba and BDH implementations may be external comparison baselines. They are not components to insert into COG.

## 1. Translate the desired qualities into measurable COG properties

| Desired quality | Question for COG's own operations |
|---|---|
| Bounded state | Do carried tensors remain fixed in history length, including real backing storage? |
| Content-based retrieval | Can COG's learned queries select relevant retained information despite distractors? |
| Expressive relational computation | Can its state, read functions and nonlinear layers bind, revise and compose relationships? |
| Sparsity | Can it skip selected updates and computations without unacceptable quality loss? |
| Efficient training | Can forward and backward use chunked computation without storing every expanded state or changing the intended gradients? |
| Efficient prefill | Can it process long prompts with good throughput and controlled temporary memory? |
| Efficient decode | Do full next-token latency and memory traffic improve, including the vocabulary projection? |
| Efficient serving | Do batching, state restoration, request isolation and rollback preserve correctness at acceptable cost? |

These are targets, not properties proved merely by naming a design sparse. Fixed state also cannot exactly remember an unbounded number of independent arbitrary facts.

## 2. Preserve the audited COG lineage

The reference is the COG-040-derived TinyStories HH model, seed 8242, width 64, two COG blocks, FFN width 1,690 and vocabulary 50,257.

Each block retains its existing three state types:

\[
r_t\in\mathbb R^{64},\qquad
S_t\in\mathbb R^{8\times8},\qquad
M_t\in\mathbb R^{24\times32}.
\]

Retain the local token frontend, COG recurrent update, direct slots, delta-rule matrix, gated memory projection, residual path, feedforward computation and tied vocabulary head as the reference. The initial sparsification study should change these operators selectively, not replace the block with a different model family.

The source identity is backbone SHA-256 `eaf5ae7973957bc68330fe754a8aa6cdb1199189413fee6995aa749f809e75c8`, family constructor SHA-256 `20782865cf7b591f2a5bf5f55f9775d27c8543a8348dd35f6d9a31919a1622a0`. The full audit remains available in the preceding mathematical report.

## 3. First sparsity target: COG's existing feedforward layer

The current operation is

\[
F(z)=W_2\operatorname{GELU}(W_1z+b_1)+b_2.
\]

Partition the 1,690 intermediate coordinates into ten groups of 169. Partition rows of W_1, coordinates of b_1, and corresponding columns of W_2 together:

\[
\boxed{F(z)=b_2+\sum_{g=1}^{10}W_{2,g}\operatorname{GELU}(W_{1,g}z+b_{1,g}).}
\]

This decomposition is exact in real arithmetic. Floating-point reduction order can produce small numerical differences. The output bias must be added once, not once per group. Full-group reference mode must use coefficient one for every group, not softmax weights.

A candidate conditional-execution operator is

\[
F_I(z)=b_2+\frac{10}{K}\sum_{g\in I(z)}W_{2,g}\operatorname{GELU}(W_{1,g}z+b_{1,g}),
\qquad |I(z)|=K.
\]

At K=10 this recovers the original grouped operation. At K<10 it is a different function. The gain does not guarantee preservation of outputs or unbiasedness for a learned top-k selection.

Selection must happen before the expensive group projections if it is to skip their work. Computing all ten groups and masking outputs does not deliver that saving.

**Unresolved training choice:** a purely hard selection index does not give an ordinary useful gradient to a learned router through the choice itself. A continuous selected gate, estimator, fixed-mask control or other learning method must be specified and validated. A straight-through approach that needs every unselected group's activation can undermine training savings. This document does not pretend that a costed router projection solves router learning. The proposed 64-to-10 router is accounted separately, not claimed implemented.

## 4. Second sparsity target: coordinates in COG's existing associative memory

COG already computes

\[
M_t=M_{t-1}+\beta_t k_t(v_t-M_{t-1}^Tk_t)^T,
\qquad m_t=M_t^Tq_t.
\]

Consider selecting coordinates of the existing key and query before normalization:

\[
\widetilde k_t=\operatorname{normalize}(\mu_t\odot k_t^{raw}),
\qquad
\widetilde q_t=\operatorname{normalize}(\nu_t\odot q_t^{raw}),
\]

where mu and nu are binary supports in the existing 24-coordinate address space. Use those vectors in the same COG delta rule.

For a row i outside the write support,

\[
\widetilde k_{t,i}=0\quad\Longrightarrow\quad M_{t,i,:}=M_{t-1,i,:}.
\]

This proves that unselected rows can be left untouched. No new full-matrix decay is introduced. Query support can differ from write support. With all coordinates selected, the original normalization and update are recovered.

The matrix still occupies 24×32 scalars. Sparse access does not imply that accumulated state remains sparse or that its allocation shrinks. With s_k selected key coordinates and s_q query coordinates, the selected matrix work is approximately

\[
(2s_k+s_q)\,32\text{ MACs per block},
\]

excluding addressing projections, support selection, normalization, gates and dispatch. A dense projection followed by masking still pays its full projection cost.

Sparse support may increase routing mismatch or reduce address discrimination. The general interference identity remains proportional to q^T k; sparsity does not guarantee reliable retrieval. A specialized sparse execution path and quality evaluation are required.

## 5. Improve the desired qualities through COG operations

Keep these interventions separate from initial sparsification so their effects can be identified.

**Contextual slot routing.** The current local router sees five token IDs. A COG-specific extension can use its existing fast recurrent output:

\[
\text{routing logits}_t=\text{local logits}_t+W_{ctx}[u_t;r_t].
\]

Zero-initializing W_ctx preserves the original logits. The fast scan runs first; routing coefficients are then generated; the slot/matrix scans follow. This remains a staged parallel formulation because the fast state does not depend on the slot or matrix state. Putting the same layer's previous matrix read nonlinearly into update coefficients requires a new algorithmic analysis.

**Joint access to existing memory.** Analyze independent gates for COG's slot and associative reads. This addresses the audited role restriction without adding another architecture. Dense-compatibility mode must retain the original role masks; an altered read path is a separate behavioral change.

**Retention.** Analyze the original fast-vector gate and its 0.99 cap as its own intervention. Longer timescales may help but do not eliminate matrix interference or slot collision. Changing this gate is not required simply to make the FFN sparse.

**Relational expressiveness.** Test whether COG's existing associations, gated reads and nonlinear transformations can support entity binding, corrections and relation composition. Any additional query/refinement operation should be derived from those COG states and costed explicitly. There is no proof of arbitrary Transformer-equivalent expressiveness here.

## 6. Corrected costs at the actual audited size

Across two blocks the original FFN costs 432,640 MACs per token. A separate 64-to-10 router in each block adds 1,280 MACs per token and 1,300 parameters including biases.

| FFN execution | FFN plus router MACs/token |
|---|---:|
| Original dense, no added router | 432,640 |
| Two of ten groups | 87,808 |
| Five of ten groups | 217,600 |
| Ten of ten groups with router overhead | 433,920 |

The full vocabulary projection alone costs 50,257×64=3,216,448 MACs per decoded token. The reductions above are not whole-model speedups. The accompanying calculator explicitly labels its FFN-plus-vocabulary subtotals; it excludes other COG computation and all implementation overhead.

The existing logical state remains 8,736 bytes per sequence. Removing the audited zero-padding separately reduces it to 7,200 bytes. FFN sparsity itself does not reduce that state, and neither figure includes model weights, retained backing storage or workspaces.

This accounting concerns COG-040 itself. The former hybrid's size, cache and computation estimates are withdrawn from the current recommendation.

## 7. Validation order

1. Verify the grouped dense FFN and full-support matrix paths against the source, including biases, gradients, streaming, chunk boundaries and nonzero incoming state.
2. Define and test sparse selection and its learning rule. Measure skipped work, allocated weights/state, support coverage and routing stability separately.
3. Compare COG sparse variants against dense COG at equal exposure and explicit parameter/state budgets. Evaluate routing and read-access repairs independently before combining successful changes.
4. Use GRU, optimized attention, Mamba and BDH as external measuring sticks. They do not become parts of the architecture.
5. Measure training memory/throughput, prefill latency and peak memory, full decode latency, concurrency and restore cost alongside retrieval and relational quality.

The supplied scripts perform arithmetic accounting only. No new sparse neural-model training, PyTorch gradient verification or hardware speed measurement has been completed. The next implementation is an exact decomposition of the existing COG operators followed by controlled sparse variants.
