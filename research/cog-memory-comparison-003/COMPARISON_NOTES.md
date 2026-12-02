# Native COG temporary readout comparison: implementation notes

`comparison.py` owns no persistent recurrent state. It generates two associative queries and two direct-slot probability vectors from a 32-feature context computed from the existing normalized input and fast recurrent state. The parent must supply causal, inclusive memory reads. The four-row table is ordered associative-0, associative-1, direct-slot-0, direct-slot-1; the slot payloads are projected from 8 to 32 features.

```python
module = MemoryComparison(mode='pairs', pair_set='all', projection='concatenated')
context = module.context(u, r)                  # [..., 32]
associative_queries, slot_weights = module.queries(context)
# associative_queries: [..., 2, 24]; slot_weights: [..., 2, 8]
table = module.assemble(associative_reads, slot_reads)  # [..., 4, 32]
addition = module.combine(table, context)       # [..., 64]
```

The parent integrates `addition` after the original memory-mixing residual and before the existing normalized FFN. The comparator changes no same-layer write equation or retained-state shape. Later layers normally receive the modified representation, so their numeric writes can change once the branch learns; unchanged write equations should not be confused with identical learned trajectories.

## Controls and parameter accounting

| Mode | Raw-content route | Nonlinear route | Allocated parameters per block |
|---|---|---|---:|
| `pooled` | Mean of four rows, linear 32→64 | None | 8,544 |
| `linear` | Ordered flatten, linear 128→64 | None | 14,688 |
| `independent` | Same flatten route | Shared per-row 68→32→32, mean, 32→64 | 20,016 |
| `pairs` | Same flatten route | Shared per-pair 168→32→32, mean, 32→64 | 23,216 |

The common components are context 128→32 plus GELU, associative query head 32→48, slot query head 32→16, and bias-free slot projection 8→32. Only nonlinear modes allocate the 4x4 learned row-role tags. There are no dormant tag parameters in the linear-only controls. All output projection weights initialize to zero; their biases are absent.

Pooled is a strict linear mean-pooling control, not parameter matched to the other modes. The additional `linear` mode gives independent/pairs the same raw-content map, allowing a cleaner examination of their nonlinear branches. All modes still differ in total parameters and compute; a wider native COG control remains necessary for a capacity comparison.

`all` evaluates twelve ordered non-self pairs; `cycle` evaluates only `(0,1),(1,2),(2,3),(3,0)`. The pair set is fixed before the expensive relation projection. No all-pairs tensor is computed then masked. The cycle is a sparse fixed comparison graph, not learned sparse memory addressing. Associative queries are dense over 24 coordinates, and soft slot weights are dense over eight slots.

Both nonlinear branches use a shared 32-unit GELU network and a 32-dimensional output. Pair features are `[bi,bj,bi-bj,bi*bj,context,tag_i,tag_j]` with width168. Independent-row features are `[bi,context,tag_i]` with width68. The ordered pair inputs make directional interactions representable; they do not prove that the model learns useful relations or that an all-directed-pair average is always sensitive to every partner permutation.

## Zero-output compatibility and gradient staging

For finite inputs, every new addition is exactly zero at construction. This preserves the parent representation mathematically. The parent multi-query read kernel may reorder floating-point operations on the original query; end-to-end compatibility still needs its own declared numerical tolerance.

At that endpoint, the output maps receive task gradients, but the zero maps block task gradients to queries, slot projection, tags and the internal relation network. Those paths become trainable after the output maps move away from zero. Tests explicitly check this staging; zero initial inner gradients are not falsely reported as a broken implementation or as immediately learned retrieval.

## Optional factorized first projection

The default remains `projection='concatenated'`. Only pairs mode uses the alternative `projection='factorized'`. It retains exactly the same parameters, state-dict layout and mathematical function.

Partition the first relation weight into `Wa,Wb,Wdiff,Wprod,Wc,Wtagi,Wtagj`. Its preactivation is:

\[
(W_a+W_{diff})b_i +(W_b-W_{diff})b_j
+W_{prod}(b_i\odot b_j)+W_c c
+W_{tagi}\tau_i+W_{tagj}\tau_j+b.
\]

The implementation projects individual rows, context and tags once, then gathers only configured pairs. Only the product projection is evaluated for each pair. It does not build the width168 concatenated pair features during the factorized path. `pair_features` remains available for diagnostics and the reference path.

For four rows and P selected pairs, major MACs in the first relation projection are:

- Concatenated: `P * 168 * 32`.
- Factorized: `2 * 4 * 32 * 32 + P * 32 * 32 + 32 * 32 + 2 * 4 * 4 * 32`, or `10,240 + 1,024P`.

Thus P=12 changes this projection from64,512 to22,528 MACs; P=4 changes it from21,504 to14,336 MACs. These exclude weight-combination additions, gathering, temporary storage, normalization, other projections and backward. They are not measured speedups. The combined row-weight expressions also allocate small temporary tensors and retain autograd paths, so real memory and latency must be measured before choosing a default.

This algebra exposes a redundancy in the proposal: because the first operation is linear, separate difference features do not expand its representable function class beyond unrestricted ordered `bi,bj` weights. Their effect can be absorbed into those two weight matrices. Retaining `Wdiff` keeps the original parameterization and its gradients; deleting it would change optimizer dynamics and regularization and is not done here. The product features remain a distinct bilinear contribution.

## Engineering checks

Six comparison test methods passed, covering FP32/FP64 shape/query normalization, exact zero output, initialization gradient staging, nonzero inner gradients after an explicit manual head perturbation, ordered difference/product/tag features, selected pair execution, independent-row isolation, double-precision gradcheck, serialization, empty inputs and hand-checked parameter counts. The manual perturbation is an engineering fixture, not training.

Three factorization test methods passed, with heads manually opened so zero outputs could not hide errors. They cover preactivations, relation vectors, final outputs, input gradients and every parameter gradient in FP32/FP64 for both all-pair and cycle modes. Maximum FP32 final-output discrepancy was5.96e-8; maximum parameter-gradient discrepancy was1.91e-6. FP64 parameter-gradient discrepancy was at most2.72e-15. A guard test proves the factorized combine path never calls concatenated `pair_features`.

No benchmark, optimizer update, scientific fit or quality claim was performed in these component tests. Configuration (`mode`, `pair_set`, `projection`) must accompany serialized parameters.
