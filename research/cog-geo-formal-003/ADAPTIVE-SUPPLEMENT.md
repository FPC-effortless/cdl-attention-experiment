# Adaptive depth and width: mathematical supplement

8 December 2026. Six additional paper proofs, not additional Lean certificates. Extends COG-GEO-FORMAL-003. Inspected adaptive.py and width.py at the user-supplied FUSION-002 commit a40e2b801bff0b10fe5539e7b46f886858144c6b. Historical numerical results were not rerun.

## 1. One memory commitment

Write a native block as (h1,snew)=B(x,sold), followed by h(j+1)=h(j)+a(j)F(h(j)). If F and the halting controller cannot mutate snew, every refinement depth returns the same selected-block memory snew for the same block input and initial memory.

Proof: after the single call to B, snew is absent from the assignment targets. Induct over refinement steps. This proves local memory isolation. Downstream layers receive changed h and can produce changed memory. If earlier adaptive layers change this block's input, its memory may change too. It is not a whole-model unchanged-memory theorem. The inspected implementation calls the native parent once and returns its state after the extra FFN passes.

## 2. Sparse width equals a dense masked FFN

Partition the intermediate coordinates into disjoint groups G. For input x, let u=phi(Wup x+bup), and define Fg(x)=Wdown[:,g]u[g]. For a selected set A,

F_A(x)=bdown+sum_{g in A} Fg(x).

This equals Wdown applied to u with every unselected coordinate zeroed, plus bdown.

Proof: partition the matrix-vector product by columns and omit zero summands. The activation must act coordinatewise, the up-layer bias must be sliced consistently, and the down bias must be added once. A normalization across intermediate groups or differently sampled dropout can invalidate this argument. Full selection recovers the original FFN. Selection of two groups does not recover the original full FFN in general.

For training, equal gradients additionally require identical differentiable gates and surrogate rules. With fixed masks and the same selected-score straight-through gate, both implementations express the same differentiable selected sum; their derivatives agree wherever defined, up to floating arithmetic. No derivative through the discrete top-k decision is claimed. The inspected width code uses this selected-score surrogate in both paths.

## 3. Halting and causal execution

Suppose a position's stopping decision uses only its current representation, refinement acts separately on each position, and the maximum depth is K. If the entering representations are causal, all refined outputs are causal and each position executes at most K passes.

Proof: induction over the K local steps preserves dependence only on the same position's entering causal representation. Removing stopped positions from execution preserves forward outputs when their subsequent transitions are identities. Chunk equivalence additionally requires identical entering representations, position-independent normalization, matched stochastic behavior and identical routing decisions. Small floating errors near a stopping threshold can change decisions, so numerical prefix agreement is not guaranteed merely by exact-arithmetic causality.

## 4. Skipping depth can change the training gradient

The dense straight-through update h'=h+a_ST F(h) has forward a_ST=0 for a halted position but can have nonzero derivative with respect to router parameters: d h'/d theta includes F(h) d a_ST/d theta. Omitting F(h) removes the information required for that term.

Proof: apply the product rule. A zero forward gate does not imply a zero surrogate derivative. In the inspected depth code, alive multiplies straight-through gates across passes, so this issue can persist after halting. Therefore active-position execution preserves the hard forward computation but does not automatically preserve this dense training estimator. A sparse training design must either retain/recompute the required counterfactual branch values, prove their derivative contribution vanishes, or explicitly adopt and evaluate a different estimator. Nonzero router gradients alone do not establish an unbiased or effective learning rule.

## 5. Exact operation accounting

Let group g contain m_g intermediate neurons and let the FFN input and output widths be d_in,d_out. For executed position/pass pairs E, the up/down matrix MAC count is

MAC=(d_in+d_out) sum_{(t,j) in E} sum_{g in A(t,j)} m_g.

Proof: each selected intermediate neuron needs d_in multiplications for its up projection and d_out for its down projection. Sum over executed neurons, positions and passes. Bias, activation, normalization, routing, gathers, scatters and memory traffic are additional costs.

For the reported 979-neuron four-group partition using floor boundaries, sizes are 244,245,245,245. Selecting two groups activates either 489 or 490 neurons: 49.9489% or 50.0511% of full width. Exactly 50% is an aggregate or rounded result, not a per-position identity. With truly equal groups, two of four and average depth 2.5 gives 1.25 times one full-width pass. This compares FFN matrix work only. With depth fixed to four during masked training, half width gives approximately twice the original one-pass matrix work.

Wall-clock speed does not follow from this count; dispatch overhead and utilization can dominate. Shared weights reduce parameter duplication but repeated passes still require computation and training activations.

## 6. Compatibility with affine scanning

An input-derived affine recurrence can be scanned first, and then refined pointwise with bounded adaptive depth. The refinement preserves that layer's scan formulation because it does not modify the scanned coefficients. Later feedforward layers can consume its results and construct their own coefficients.

Proof: the recurrence's state sequence is unchanged by a subsequent function of its outputs. Layerwise evaluation produces the same inputs for the next layer. This requires refinement results not to feed back into the same layer's earlier or future coefficient generation through a new recurrent connection. An upper-to-lower feedback bus, state-aware halting that mutates memory, or repeated native recurrence requires a new derivation. Nonlinear FFN refinement itself is not an affine prefix scan.

## Architectural consequence

The supported composition is: one native memory transition, then bounded local shared computation with selected neuron groups, then the next layer. Geometric binding and direct-address memory remain separate candidates until integrated and checked. The FUSION-002 implementation does not inherit every GEO theorem automatically.

These proofs do not establish improved language quality, convergence, sparse training speed, semantic routing, or superior intelligence per FLOP. The useful new constraint is precise: preserve the memory boundary, preserve the selected FFN algebra, and state any change to the depth router's gradient estimator explicitly.
