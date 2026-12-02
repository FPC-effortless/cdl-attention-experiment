# COG agent memory: task continuity and indexed per-token operations

## Corrected objective and status

The primary goal is successful long-running agent work: preserve goals and constraints, remember current facts, handle corrections, resume unfinished work, and choose valid next actions despite interruptions and distractors. Language loss is a compatibility and cost diagnostic, not the memory success criterion.

The completed Memory Comparison003 study trained independent 128-token windows with state reset at every window. It did not measure long agentic task continuity. Its pair-versus-independent language tie cannot establish which memory is better for agent work. Both remain controls for the correct task evaluation; the original remains the serving-efficiency reference. No current long-agentic success score is justified by that study.

This package contains an audited design, a fixed-route indexed-memory operator reference, engineering checks, and an evaluation protocol. It is not a trained COG release. Routing from raw language, reliable semantic identity, protected-record policy and graph-link management remain implementation/training work. No new external training job is launched by this package.

The implemented primitive passed six engineering checks, including 12 FP64 forward/continuous-gradient cases, finite-difference gradients, unchanged-row checks, selected-row in-place decode, and two 4,096-step streams processed in different chunk boundaries. Maximum tested forward/state discrepancy was 4.44e-16 and gradient discrepancy 3.55e-15. These checks use supplied routes and do not measure learned memory or agent success. Exact receipts are in INDEXED_MEMORY_CHECKS.json and implementation limits in INDEXED_MEMORY_OPERATOR.md.

## What the existing implementation actually computes

For its associative matrix M, COG computes:

\[
M_t=M_{t-1}+\beta_t k_t(v_t-M_{t-1}^{\mathsf T}k_t)^{\mathsf T},\qquad b_t=M_t^{\mathsf T}q_t.
\]

For any fixed old query q, a new write changes its read by:

\[
\Delta b(q)=\beta_t(q^{\mathsf T}k_t)(v_t-M_{t-1}^{\mathsf T}k_t).
\]

Thus an unrelated write can alter an old association when its key overlaps the old query. More read queries do not repair overwritten information. Normalized keys and bounded update coefficients help numerical behavior; they do not guarantee semantic isolation.

Current decode can query fixed state without iterating over historical tokens. The actual chunked prefill implementation nonetheless computes within-chunk key/key and query/key matrices, with chunk size32. It avoids a global history-sized quadratic matrix, but it is not a zero-token-pair implementation. Added soft-slot reads also average fixed slots using soft weights.

The original slot role and address controller comes from the current token plus four prior token embeddings. Its original slot-write decision is therefore not directly conditioned on the full task state. This is a concrete limitation to investigate, alongside the short-window training regime.

A matrix update followed by a query projection is not automatically an alternative to all attention: linear attention can also be written as a recurrent matrix-state operation. We should describe actual operations rather than claim novelty from removing softmax. References: https://proceedings.mlr.press/v119/katharopoulos20a.html and https://arxiv.org/html/2406.06484v3 .

## Proposed native indexed operation

Let h_t be the current causal token representation, including an explicitly available task-context representation. Compute per-token control/value features:

\[
q_t=W_Qh_t,\quad k_t=W_Kh_t,\quad v_t=W_Vh_t,\quad \beta_t=\sigma(w_\beta^\mathsf T h_t).
\]

The roles of Q/K/V are preserved, but the retrieval operation changes:

| Signal | Role in indexed COG |
|---|---|
| Q | Predict the bounded address(es) of information needed now |
| K | Predict the identity/address of a record to create or update |
| V | Encode the payload to put in that record |
| Write decision | Skip, insert, replace, merge, clear or mark complete, subject to record policy |

A shared address convention must align read and write identities. For S fixed slots and at most R reads:

\[
a_t^w=\rho_K(k_t),\qquad a_{t,j}^r=\rho_Q(q_t,j),\quad j=1,\ldots,R.
\]

Here rho returns integer addresses, not a probability distribution over historical tokens. A hierarchical router or a learned bit code can avoid scoring every slot. For S=2^b, a proposed bit code is a=\sum_{i=0}^{b-1}2^i\mathbf1[z_i\ge0]. This is an untrained routing choice; it does not solve semantic matching or collisions by itself. Hashing raw token spellings is insufficient for paraphrases and cross-turn reference resolution.

With M in R^(S x d_v), a validated write updates only its selected row:

\[
M_t[a_t^w]=(1-\beta_t)M_{t-1}[a_t^w]+\beta_t v_t,
\qquad M_t[s]=M_{t-1}[s]\ \text{for }s\ne a_t^w.
\]

For a replacement of an exact current fact, use beta=1; blending old and new dates or statuses is generally inappropriate. The reference operator supports the affine payload update and a skipped write. Typed operations and policy checks are design requirements, not capabilities already implemented in that operator.

The read is an indexed gather:

\[
b_{t,j}=M_t[a_{t,j}^r],\qquad
h'_t=h_t+F(h_t,b_{t,1},\ldots,b_{t,R},\text{validity}).
\]

There is no query/history-key score matrix, no softmax over stored history, and no weighted sum over all past tokens. Fixed-slot selection can broadly be described as selective access, but the concrete operator is address prediction plus gather/scatter. It does not append a transformer, Mamba or BDH block.

Writes and reads must be causal. The reference uses inclusive reads after the current token's write; a read-before-write policy is a separate declared choice. A token can compute features without committing a write, preventing every distractor from modifying durable task records.

## Why this can protect long tasks—and where it can fail

Nonselected rows are exactly unchanged. This removes diffuse numerical interference between different physical addresses, conditional on correct allocation, routing and update decisions. It does not prevent a wrong route from overwriting the wrong fact.

Task records need fixed-size metadata: owner identity/tag, validity, version/generation and protection/completion flags. These bytes count in the state budget. A bounded number of candidate locations can be checked for identity or an empty/unprotected entry. If all candidates are occupied, reject/abstain or invoke a declared eviction policy; do not silently claim a successful write. Bounded probing can reject a write even when some unprobed slot is free.

Suggested record roles:

- Active goals and user constraints persist until an authorized superseding event.
- Current entity facts update by identity and version, rather than by unrelated recency.
- Pending actions remain open until the required evidence establishes completion.
- Disposable working notes may be evicted first when capacity is tight.

Protection policies do not constitute learned understanding. Oracle structured record labels must be reported separately from a model that infers these labels correctly from raw text or tool output.

For graph-like composition, a record may carry a fixed number of typed links, such as a task's prerequisite and confirming result. A read can follow at most H hops and R branches per declared schedule. Use generation-qualified links to reject references to reused slots. This enables sparse record interactions without comparing every token pair. Graph metadata and traversal are proposed extensions, not implemented in the payload operator.

No finite-precision bounded state can exactly preserve arbitrarily many independent facts indefinitely. Retention must be stated against occupancy, payload entropy, distractor load and update count. The desired behavior beyond capacity is explicit misses/controlled eviction, not confident invented history.

## Training and execution costs

| Operation | Cost with fixed S, R and payload width d_v |
|---|---|
| Persisted payload | O(S d_v), plus all record metadata |
| Indexed decode read/write | O((R+1)d_v), plus projections, routing, bounded collision checks and controller |
| Projection/router | Count separately; a dense S-way router is O(dS), a hierarchical/bit route can have O(d log S) cost per requested address |
| Prefill payload work, ideal segmented implementation | Linear in events and reads, plus routing/grouping |
| Reference segmented implementation | Sorting/grouping plus O(W log W d_v) scan work and O(TR log W) read lookup for W writes in a sequence of T tokens |
| Training | Requires write/read history, gradients and activation management; fixed inference state does not imply constant training memory |

A same-slot affine update has composition law:

\[
(a_2,b_2)\circ(a_1,b_1)=(a_2a_1,b_2+a_2b_1),
\]

which is associative. Therefore known causal write addresses can be grouped by slot and processed with a segmented prefix scan, preserving time order within each slot. Reads locate the latest applicable prefix for their address and time. This needs neither token-token dot products nor a T x S x d_v copy of every full memory state. The reference is an algebra/correctness implementation, not an optimized GPU kernel or measured speedup.

There is an important dependency condition: addresses, gates and payloads must be available before that layer's scan. If a controller requires the same layer's previous memory read to decide its next write, full sequence-level precomputation is no longer valid. Such a controller requires sequential or chunk-boundary decisions. The implementation must not claim both unrestricted state-dependent control and an unconditional parallel scan.

Integer routing has no ordinary gradient through its address choice. The reference differentiates payloads, update coefficients and initial payload state, with supplied fixed routes. Learned routing requires explicit address-consistency/operation supervision or a declared sparse stochastic/surrogate estimator. A straight-through estimator is biased; replacing hard gathers during training with dense weighted slot reads changes compute and must be disclosed.

Training for the user's goal should carry memory through task episodes. Chunking may limit activation storage, but must not silently reset the task. Truncated gradients limit credit to earlier writes; checkpointed replay or task-specific write/address supervision must make that limit explicit. Train on goal retention, corrections, delayed tool results, pending actions and valid next actions. Language modeling remains auxiliary, not the selection criterion.

## Evaluation decision

The primary endpoint is strict whole-task success with all required constraints respected and no false completion. Also report goal retention, stale-fact use, missed obligations, recovery after restart, appropriate abstention, occupancy failures and cost per correctly completed task. GPU prefill, decode, memory residency and checkpoint/restore costs remain separate measurements.

A relevant first task family for Woyengi is research-job coordination: preserve the approved compute budget and four-run objective, remember exact run identities, distinguish provider completion from verified training completion, wait for delayed receipts, apply a later correction, and resume after a process restart without duplicating jobs or prematurely declaring the study finished. The simulator uses inert tool calls and hidden ground truth; the model must infer task state from the observations it actually receives.

Evaluate a structured oracle-control track first to isolate storage semantics, then a raw text/tool event track without supplied identities, addresses, operation labels or correct actions. Neither track substitutes for the other. Include an exact-store control, original COG, independent-read and pair COG, and matched conventional controls under declared budgets. See AGENT_MEMORY_EVALUATION.md for the proposed protocol.

LongMemEval evaluates extraction, multi-session reasoning, temporal reasoning, updates and abstention and is useful supplementary coverage. It is not by itself a closed-loop long-agentic task success benchmark: https://arxiv.org/abs/2410.10813 .
