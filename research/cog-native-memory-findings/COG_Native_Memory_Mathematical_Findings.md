# Native COG memory: mathematical findings and measured faults

This analysis concerns the 132,028-parameter event controller used in studies 006/008: two width 64 native COG blocks with a structured 123-feature input and five decision heads. It is a from-scratch task controller derived from the audited COG-040 core, not a new result for the larger COG language checkpoint. No Transformer or Mamba block was added to COG.

## What each event computes

The current event is encoded as a 64-dimensional vector. A shared router produces four role logits, eight direct-address logits and eight direct-payload logits. Role and direct-address selection are one-hot in the forward pass, with straight-through soft gradients during training. The roles are background association, direct write, direct read and direct erase. The two blocks share these routing decisions; each block has its own continuous background keys, queries and values.

For one block, write its meaningful state as a short recurrence $r\in\mathbb R^{64}$, direct slots $S\in\mathbb R^{8\times8}$, and associative memory $M\in\mathbb R^{24\times32}$. The operations are:

| Operation | Mathematical role | Actual implementation issue |
|---|---|---|
| Input projections | Produce roles, addresses, values and gates from the current representation | Dense projections execute even when their eventual route is inactive |
| Short recurrence | $r_t=g_t\odot r_{t-1}+(1-g_t)\odot\tanh z_t$ | Direct old-state retention is at most approximately 0.99 per event |
| Direct slots | Replace one selected row on write, zero it on erase, retain all other rows | Selection is sparse, but the reference constructs/scans all slot rows |
| Associative write | Correct the stored value along the current key direction | Dense keys update the whole 24-by32 matrix; keys can interfere |
| Associative read | Query the fixed matrix after the current write | No historical token list is required; read/write order can matter |
| Output and feedforward | Gate the selected memory message, add residual transforms and a dense 256-wide feedforward network | Hard routing does not make the feedforward network sparse |

For a direct-slot row $i$, let $a_t$ be the one-hot address, $w_t$ the write-or-erase indicator, and $p_t$ the write payload (zero for erase). Then

\[
S_t[i]=(1-w_ta_t[i])S_{t-1}[i]+w_ta_t[i]p_t.
\]

Rows with zero write gate preserve their values. This is useful for long-lived facts, provided the learned router chooses and protects the right rows.

The background memory computes

\[
k_t=\operatorname{normalize}(W_k u_t),\quad
q_t=\operatorname{normalize}(W_q u_t),\quad
v_t=\tanh(W_vu_t),
\]

\[
\beta_t=\sigma(w_\beta^\mathsf Tu_t)^2\,\mathbf1\{\text{background role}\},
\]

\[
e_t=v_t-M_{t-1}^{\mathsf T}k_t,\qquad
M_t=M_{t-1}+\beta_t k_t e_t^{\mathsf T},\qquad
y_t=M_t^{\mathsf T}q_t.
\]

This supplies separate learned write, content and read computations without storing or comparing against every historical token. Its serial arithmetic is $O(KV)$ per event and its persistent matrix has $KV$ scalars. It is not a proof of Transformer-equivalent capacity: many past events share the same finite matrix.

For an older association represented by direction $a$, a new write changes its readout by

\[
M_t^{\mathsf T}a-M_{t-1}^{\mathsf T}a
=\beta_t(k_t^{\mathsf T}a)e_t.
\]

Orthogonal write directions do not interfere in this expression. Overlapping directions can. A supplied one-hot address removes cross-row interference but also changes the learned function and imposes a finite slot-capacity problem; its fast timing cannot be treated as evidence for a trained sparse router.

## Complete surrounding computation

Affine maps below include their learned biases. The event encoder is $h^0_t=\operatorname{GELU}(\operatorname{LN}(W_xx_t+b_x))$, where $x_t\in\mathbb R^{123}$. One projection of $h^0_t$ produces role logits $\ell^r_t\in\mathbb R^4$, direct-address logits $\ell^a_t\in\mathbb R^8$, and payload logits $\ell^p_t\in\mathbb R^8$. Define $H(p)=\operatorname{onehot}(\arg\max p)$ for forward execution. Then $\rho_t=H(\operatorname{softmax}\ell^r_t)$ and $a_t=H(\operatorname{softmax}\ell^a_t)$. Each layer maps the *soft* payload distribution through its own matrix: $p_t=\tanh(P_l\operatorname{softmax}\ell^p_t)$. Payload selection is not hard one-hot selection.

For a layer input $h_t$, let $u_t=\operatorname{LN}(h_t)$. Split its input projection into $z_t$ and gate logits $b_t$. The raw retention vector is $0.5+0.49\sigma(b_t)$; averaging each adjacent pair and repeating its mean yields $g_t$. The short recurrence is $r_t=g_t\odot r_{t-1}+(1-g_t)\odot\tanh z_t$.

With role coordinates numbered 0 through 3, direct writes use $w_t=\rho_{t,1}+\rho_{t,3}$ and payload $\rho_{t,1}p_t$. A read of the updated slots is $d_t=S_t^{\mathsf T}a_t$. Combine direct and associative reads as

\[
m_t=(\rho_{t,1}+\rho_{t,2}+\rho_{t,3})d_t+\rho_{t,0}y_t.
\]

The layer then computes

\[
f_t=r_t+\sigma(C_l(u_t+r_t))\odot D_lm_t,\qquad
\tilde h_t=h_t+O_lf_t,
\]

\[
h'_t=\tilde h_t+W_{2,l}\operatorname{GELU}(W_{1,l}\operatorname{LN}(\tilde h_t)).
\]

The feedforward hidden width is 256. After two such blocks, final normalization and a 64-wide GELU trunk feed five independent linear heads: operation (5 classes), owner (4), field (3), payload (4) and action (6). The payload-head output is a choice among the current four offered candidates; it is distinct from the eight-dimensional direct-slot payload above. Confusing these two meanings of “payload” would obscure what is actually supervised.

During training, $H(p)$ is implemented as $H(p)+p-\operatorname{stopgrad}(p)$. Its forward value is discrete, but its derivative follows the soft probabilities. This is a biased straight-through surrogate, not the true derivative of the hard selection. Neither this estimator nor one-hot forward choices guarantees that the router learns useful addresses. Skipping inactive branches can preserve the hard forward result while changing this surrogate gradient: inactive branch outputs can still contribute to derivatives of the router. Sparse inference and sparse training therefore need separate correctness and cost tests. Training also retains or recomputes activations across events; bounded inference state alone does not imply bounded total training memory.

## What the recurrence guarantees, and what it does not

With unit-norm keys, define $A_t=I-\beta_t k_tk_t^{\mathsf T}$. The same update is $M_t=A_tM_{t-1}+\beta_tk_tv_t^{\mathsf T}$. Its eigenvalue along $k_t$ is $1-\beta_t$, and its orthogonal eigenvalues are 1. Holding the input sequence fixed, perturbations in old memory therefore cannot grow in spectral norm under this update when $0\le\beta_t\le1$. A write reduces its own key's residual exactly to $(1-\beta_t)e_t$. This is a conditional memory-operator guarantee, not a bound on the full model's Jacobian: projected inputs, gates and later-layer keys can change with earlier hidden states.

The serial implementation applies the rank-one correction directly. Forming and composing full $K\times K$ matrices is optional and can be much more expensive. Unrolling the recurrence expresses the final state as transformed contributions from earlier events, but execution does not enumerate or compare the current query against all those events. Querying the compressed state is the mechanism that supplies Q/K/V-like roles with a fixed storage budget.

Normalized keys can have norm below one when their raw vector is near zero; then the exact same-key residual factor is $1-\beta_t\|k_t\|_2^2$. Conditional non-expansion also does not imply bounded absolute memory values. The independent review constructs bounded writes with orthogonal increments for which $\|M_T\|=\sqrt T/8$. Fixed state size and bounded numerical magnitude are distinct properties.

## Findings that have evidence

**The reported parameter count included unused rows.** The two blocks compute 32-row key and query projections, then discard their first eight rows. Across weights and biases this leaves 2,080 parameters with no effect on outputs. A deterministic perturbation of those rows preserved all logits and states bitwise. The 132,028 count is a valid nominal trainable count, but the field named `active_parameters` overstates use. Removing these rows would leave 129,948 parameters, assuming no other dead parameters. The GRU has 132,643 nominal parameters. Exact pruning is feasible; a speed improvement is not established, because smaller matrix shapes can change hardware efficiency.

**The short channel is not the long-memory mechanism by itself.** Holding inputs and gates fixed, its direct old-state derivative is the product of retention gates. The real-arithmetic supremum is $0.99^{4096}=1.3236\times10^{-18}$, with a maximum half-life near 69 events. FP32 saturation makes the literal maximum slightly above 0.99; the corresponding 4096-step scalar bound is about $1.32365\times10^{-18}$. This statement concerns that direct channel, not the whole nonlinear model or its other memories.

**Logical state and retained storage differed materially.** The implementation pads each 8-by8 direct bank to 8-by32 before concatenating it with the 24-by32 background matrix. Across two blocks, 192 zero floats per block account for 1,536 bytes. The current logical state is 8,704 bytes per stream; a separate-bank layout needs 7,168 bytes. Actual trained-state packing/unpacking and 12 continuations were verified, but the frozen scientific model retains its old layout.

A second, independent issue is a final-state view retaining its 64-event recurrence chunk after prefill. For 512-event prefill, observed backing storage was 40,960 bytes per stream although logical state was 8,704 bytes. A separate compaction utility reduced backing to 8,704 bytes and preserved state and subsequent outputs bitwise in 12 CPU cases. Packing the padded slots and compacting a retained view are different changes. Neither improves memory quality, and their GPU costs have not been measured.

**Hard routing is not yet sparse execution.** On 64 previously inspected 006 diagnostic episodes, 22,352 nonpadding events were examined. All 2,112 action-phase events selected the background role, so the immediate direct-slot output was masked out on those events. Earlier direct reads may still affect other states. This pattern does not establish why tasks failed, nor does it establish that the direct bank is globally unused. The reference still computes dense projections, scans and the background update before applying role masks.

**Direct-slot routing cannot follow a newly retrieved pointer within this two-layer pass.** The current-observation router executes before either layer, and both layers receive the same direct address. The second layer therefore cannot change its direct address in response to the first layer's retrieved content. Associative queries can still depend on the transformed representation, and a later event can expose an actual external read receipt. The restriction is specifically on within-pass direct routing. A native extension can recompute the route from each layer's input representation, allowing layer two to use layer one's retrieval. Feeding a layer's own previous state into its router is a stronger change that generally removes the input-conditioned affine transition used by parallel prefill. These two changes must not be treated as the same optimization; either requires a learned-routing comparison at matched budgets.

**The action-write hypothesis did not yield a simple repair.** On 32 previously inspected short sessions, the unmodified trained controller, an intervention disabling background writes during public action phases, and an intervention reading before those writes each scored 0/32 safe completions. Unsafe attempts were 252, 249 and 252 respectively. These were inference-only causal probes with no gold inputs or new fitting; they do not establish how a differently trained controller would behave. The action routing pattern is therefore an observation to investigate, not an established explanation of failure.

**Pair-free algebra alone did not solve execution efficiency.** Completed 007 measured 40 GPU cells and checked eight CUDA parity cases. At batch 16 and 512 events, direct serial prefill took 115.055 ms versus 11.043 ms for the original chunk implementation. Forward/backward took 548.144 ms versus 40.186 ms. The same serial update was 2.62 times faster for one-event carried decode. These are isolated operators, not a full-controller speedup. The CPU full-controller follow-up showed much smaller and noisy differences.

The affine pair-free scan was also slower and its batch 16 backward peak allocation increment was 38.53 times the original operator's. It retained 32 times the logical state backing after prefill. It avoids event-pair matrices by composing dense feature-space matrices, which introduces expensive computation and intermediates. That trade does not meet the efficiency objective in its tested form.

## Changes justified by these findings

The exact one-event recurrence is an implementation candidate for decode. Its full-controller adapter preserves the existing weights, state layout and multi-event prefill; tested logits, carried states, gradients and all decision-head choices agree within numerical tolerance. A fused serial CUDA candidate moves the same event loop into a GPU kernel for prefill. It adds no architectural component or parameter. Its numerical device validation and matched timings are a separate 009 experiment; compilation and CPU interpretation alone are not GPU evidence.

Training memory needs separate treatment. Analytical reverse-mode equations have been checked against autograd. A checkpoint/recompute reference stores a state every $C$ events and reconstructs at most $C$ local states during reverse evaluation, requiring $O(BKV(\lceil T/C\rceil+C))$ retained forward-state storage. In one specified FP64 fixture this tensor subset fell 5.375 times, with matching gradients. Inputs, gradients, temporaries and optimizer state remain additional costs; no efficient CUDA backward has yet been demonstrated.

The behavioral question remains separate. Completed 006 had zero safe completions in 80 final sessions for COG, GRU and the stateless control. Completed 008 changed only the relative loss given to visible copying and delayed goal use, with equal data and training exposure and a fresh paired session panel. Original and revised COG both scored 0/80 safe completions; scope errors increased from 763 to 912 and unsafe attempts from 831 to 1,012. Both GRU variants also scored 0/80. The unchanged, prospectively frozen analyzer verified all four fits and 20 completed evaluation cells; the registered repair objective failed. Better copying, smaller state or faster kernels cannot substitute for safe task completion.

The current event experiment also gives every controller the same bounded external record store and supplied read protocol. A correct policy receipt refreshes the goal four observation transitions before action, even in the 4,096-event distractor setting. Its results test learned use of that interface; they do not isolate 4,096 steps of unrefreshed neural retention. The shuffled action candidates do not make the target ambiguous: the correct index is uniquely determined by the remembered numeric scope and the visible candidate array. Aggregate scope errors also include wrong-action cases, since scope is scored when the model attempts start/done but supervised when the expert chooses start/done. The next evaluation must distinguish neural-only memory from a shared-store setting, keep the semantic task fixed when adding distractor delay, and measure actual obligations, corrections and resumed actions rather than only retrospective answers.

Evidence is retained in the 007 GPU report, 009 controller/state/route/contract audits, the independent mathematical review, the 009 kernel specification and the completed 008 verified analysis. The separate 009 GPU operator experiment remains prepared and awaiting its specific private-code transfer approval; no CUDA speed result exists for that candidate.
