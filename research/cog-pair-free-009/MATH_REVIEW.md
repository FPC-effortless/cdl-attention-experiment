# Independent mathematical review of the native COG findings

Reviewed report SHA-256: `723b2f5a4f2ab77ac35acf9d8d0f3bca9a0834bef2ce9ece285672b2773f2a11`. The report's main recurrence,24-by32 background matrix, direct-slot padding and conditional short-channel retention statements match the actual006 factory. The raw `model.py` starts with an eight-value background; `parameter_budget.m` expands it to32 and pads direct slots, so the factory transformation is essential to this conclusion.

The following additions distinguish proven implementation properties from possible explanations of task failure. No frozen scientific source was changed.

## 1. Correct the meaning of active parameters

Every block evaluates `self.address(u)` and `self.readaddr(u)` with32 output rows, then permanently discards their first eight rows using `[...,8:]`. Direct addressing uses the separate shared `roles` projection. Each discarded projection prefix contains $8\times64=512$ weights and eight biases. Across two projections and two blocks:

\[
N_{\rm unused}=2\times2\times(512+8)=2080.
\]

| Accounting | COG | GRU | COG minus GRU |
|---|---:|---:|---:|
| Nominal trainable parameters |132,028|132,643|−615|
| Structurally unused COG projection parameters |2,080|—|—|
| Operational count, assuming no other dead parameters |129,948|132,643|−2,695|

The operational COG count is2.0318% smaller than GRU's nominal count;1.5754% of nominal COG parameters are in these discarded rows. The existing `active_parameters` field counts `requires_grad` parameters, so it overstates functional use. This does not invalidate the nominal count or its declared5% matching tolerance.

The actual EventCOG factory confirmed all four row/bias counts. A single deterministic CPU check on the trained006 checkpoint added7 to all discarded weights and subtracted11 from their biases; all five head logits and carried states remained bitwise unchanged. `UNUSED_PROJECTION_PARAMETERS.json` records this check. Pruning these rows is a separate exact-function candidate, not an already measured speedup: changing a32-row GEMM to24 rows may alter hardware efficiency.

## 2. The routing decision is observation-conditioned

`EventCOG.forward` computes $h_t^0=E(x_t)$ and all20 shared routing logits once, before either memory block. Consequently, for an identical public feature vector $x_t$, the hard role, direct address and direct-payload distribution are unchanged when carried neural state changes. The same role/address choice applies to both blocks. This constrains adaptive slot protection and choosing different memory banks within one event; it is not proof that it caused006's failure.

Public observations can contain an external-memory receipt, so observation-conditioned does not mean devoid of historical information. Background keys, queries and write strength are separate: block1 derives them from the current observation encoding; block2 derives them from block1's output and can therefore depend on block1's memory. Neither block directly feeds its own previous memory into its local key/query/gate projection. Adding such feedback would change the transition and generally remove the present input-conditioned affine structure used by parallel prefill; it is not a free kernel optimization.

## 3. Background reads and writes are coupled

The background role enables both the read message and $\beta_t=\sigma(a_t)^2$. At finite real logits this gate is positive. There is no separately addressable background-read-only role: a background read executes the update branch too. The actual state change can still be zero when the key or write residual is zero, or when the gate rounds/underflows to zero; a near-zero gate makes it small. Choosing another role suppresses the background output as well. A repeated read can therefore perturb stored associations. Whether learned gates actually cause harmful perturbations is an empirical question.

The post-write read expands as

\[
y_t=M_{t-1}^{\mathsf T}q_t+
\beta_t(k_t^{\mathsf T}q_t)\left(v_t-M_{t-1}^{\mathsf T}k_t\right).
\]

This makes the current-event contribution explicit. The report should also state that the direct payload is a dense softmax mixture followed by a learned map and `tanh`; only role and address are hard selectors.

## 4. What contracts, and what does not

PyTorch normalization divides by $\max(\|w\|_2,\epsilon)$, so the real-arithmetic key norm is at most one, not necessarily exactly one. For a fixed current key/value/gate, the same-key residual after writing is

\[
e_t^{\rm after}=(1-\beta_t\|k_t\|_2^2)e_t.
\]

Thus a unit key reduces that residual by $1-\beta_t$; gate one would overwrite that single association exactly. It does not preserve every other association.

For two states receiving identical keys, values and gates, put $\Delta_t=M_t-\widetilde M_t$. Then

\[
\Delta_t=(I-\beta_tk_tk_t^{\mathsf T})\Delta_{t-1},
\]
\[
\|\Delta_t\|_F^2=\|\Delta_{t-1}\|_F^2-
\beta_t(2-\beta_t\|k_t\|_2^2)\|\Delta_{t-1}^{\mathsf T}k_t\|_2^2.
\]

This is conditional non-expansion. Directions orthogonal to the write key have eigenvalue one, so no uniform strict contraction follows. It is not a bound on the full model Jacobian when projected inputs change with other memories.

Nor does it bound absolute memory magnitude under all bounded writes. In a two-key, one-value operator, choose a unit key perpendicular to the current state, fixed value$1/2$ and gate$1/4$ (both compatible with `tanh`/squared-sigmoid ranges). Each update adds an orthogonal vector of length$1/8$, giving $\|M_T\|=\sqrt T/8$ from zero. This disproves a uniform magnitude bound based only on normalized keys and bounded payloads; it is not an assertion that this trained network generates that sequence. By contrast, the short-channel convex update and direct-slot replacement keep their own coordinates within the maximum of their initial magnitude and one.

## 5. Keep derivative claims conditional

For the short channel, fixing $z_t,g_t$ gives $\partial r_t/\partial r_{t-1}=\operatorname{diag}(g_t)$, as the report states. In general,

\[
dr_t=\operatorname{diag}(g_t)dr_{t-1}
+\operatorname{diag}(1-g_t)d\tanh(z_t)
+\operatorname{diag}(r_{t-1}-\tanh z_t)dg_t.
\]

The implementation averages each pair of retention gates, tying two coordinates to one effective retention value. The conditional retention bound remains valid; it does not measure total task-memory survival.

Hard argmax routing is piecewise constant with derivative zero almost everywhere and undefined at ties. `hard(p)=one_hot(argmax(p))+(p-p.detach())` deliberately supplies a softmax surrogate gradient. Full-controller gradient-parity checks establish preservation of that implemented surrogate, not the true finite-difference derivative of discrete routing. The continuous delta-operator gradient checks remain ordinary derivative checks.

Sparse inference execution can skip inactive branches or gather only the selected direct row while preserving the hard forward result. Matching the current training surrogate is harder: differentiating a hard-selected weighted sum with its straight-through selector can require unselected branch or slot values. Simply skipping those computations can change router gradients even if forward outputs agree. Training sparsity therefore needs an explicit gradient contract and tests, separate from the inference optimization.

For a fixed background role, $d\beta/da=2\sigma(a)^2(1-\sigma(a))$; near a closed gate, both writing and this derivative are strongly suppressed. Separately, normalization can have high input sensitivity when the pre-normalization vector is small. Therefore conditional state non-expansion does not imply well-conditioned parameter/input gradients. These are mechanisms to inspect, not demonstrated causes of006's collapse.

## Source anchors

- `cog_agent_memory_006/models.py`: observation encoder, shared router, model counts and block construction; SHA `4b49690ebc77bbccb7db04c6e2f77c83c2be151e15f660cec2dda812a3fb8cd5`.
- `reference/cog040_lr_bridge/model.py`: hard selector, scan, delta update and CogLayer; SHA `eaf5ae7973957bc68330fe754a8aa6cdb1199189413fee6995aa749f809e75c8`.
- `reference/tinystories_recipe_intake/parameter_budget.py`: width64 factory and expansion; SHA `20782865cf7b591f2a5bf5f55f9775d27c8543a8348dd35f6d9a31919a1622a0`.

Only the parameter-accounting/unused-row check was newly executed for this review. It performed zero optimizer updates and no agent evaluation, GPU experiment or external submission.
