# Native COG memory for sustained agent tasks: mathematical audit

This is a source-grounded derivation and design proposal, not a trained-model result. The target is retention of task-relevant facts, commitments, updates and progress across a long interaction. Language loss is a secondary compatibility measure. The completed Memory Comparison003 study does not answer that target.

## 1. What was actually trained and measured

`recovered/evidence/cog040_memory_compare_003/train.py` records `state_reset: every independent 128-token training window`, and calls `hidden(model, micro[:, :-1])` without incoming state. Consequently, that experiment supplies no gradient path or training exposure in which a commitment must survive thousands of later tokens. Its reserved evaluation also uses independent short windows. The completed language comparison is valid for its declared task, but cannot rank long-running agent memory.

Further agent work should carry state across a session, distinguish training truncation from memory resets, and score completed actions and preserved constraints. Truncated backpropagation can carry forward state while detaching the graph, but then delayed credit beyond each truncation boundary is not automatically learned. Checkpoint/replay or appropriately designed event supervision must address that limit explicitly.

## 2. Existing native operations

In the audited two-block width64 language build, each block contains a fast recurrent vector, direct slots S in R^(8x8), and a distributed associative matrix M in R^(24x32). Memory Comparison003 preserves these writes and adds read paths. Its `model.py` lines46–87 directly show the operations below.

The recurrent context scan implements an elementwise affine update of the form

\[
r_t=a_t\odot r_{t-1}+(1-a_t)\odot\tanh z_t.
\]

Here a is constrained between approximately0.5 and0.99. This is useful recent context, but it is not by itself a protected record of an arbitrary enduring commitment.

For a hard selected direct-slot address i and write gate w, the direct-slot update is

\[
S_t[i]=(1-w_t)S_{t-1}[i]+w_t v_t,
\]

with every other slot unchanged. The four hard role choices distinguish associative processing, direct write, direct read and direct clear. On the clear role, the selected direct slot is written with zero. Current role/address decisions are produced by `Local.forward` from the current token embedding plus the previous four token embeddings. The same local `ax` is passed to all blocks.

**This five-token controller is a concrete limitation for agent memory.** Its direct write/read/clear selection does not consult the accumulated task state. Later-layer associative projections may contain earlier-layer historical context, but the local role gate remains local. More read queries do not repair a missing, wrongly addressed or wrongly cleared fact.

The current normalized associative key k_t and read query q_t have24 coordinates. With payload v_t in R^32, the exact update is

\[
M_t=M_{t-1}+\beta_t k_t\big(v_t-M_{t-1}^{\top}k_t\big)^{\top},
\qquad y_t=M_t^{\top}q_t.
\]

Here beta is a squared sigmoid times the associative-role gate, so0<=beta<=1. The update is error-correcting rather than an uncorrected sum of outer products.

## 3. Exact interference calculation

Hold an earlier fact's read query q fixed. A later write changes that read by

\[
\boxed{\Delta(M^{\top}q)=\beta_t(q^{\top}k_t)\big(v_t-M_{t-1}^{\top}k_t\big).}
\]

This follows directly by transposing the rank-one update and multiplying by q. If q is orthogonal to the new key, its immediate read is preserved. If the keys overlap, the new write can change the earlier fact's retrieved value—even if that fact remains important to the task.

For a unit key queried at its own address,

\[
M_t^{\top}k_t=(1-\beta_t)M_{t-1}^{\top}k_t+\beta_t v_t.
\]

For fixed k, the state transition matrix is I-beta*k*k^T: its eigenvalue along k is1-beta, with eigenvalue1 on the orthogonal complement. This explains targeted correction and also why overlapping write directions interfere. It does not establish preservation through an arbitrary sequence of changing keys.

There are at most24 linearly independent address directions in this bank. More than24 arbitrary independent key/value associations cannot generally all be reconstructed exactly through one unconstrained linear read map of this size. This is a statement about arbitrary linear bindings, not a universal upper bound of24 facts: structured/compressible facts and nonlinear decoders can behave differently.

Memory Comparison003's multiple queries and nonlinear comparisons do not enlarge the underlying stored state. They can expose useful content already present, but cannot recreate information erased by an earlier update.

## 4. Current prefill still includes local token-pair products

`multiread.py` implements the recurrence with chunk length C=32. Within a chunk, it computes both `kk @ kk.T` and `queries @ kk.T`, followed by a causal triangular solve. Thus it does not create a global T-by-T attention table, but it does perform token-to-token dot products inside each chunk.

If e_t denotes the write correction, the chunk identity is

\[
e_t=\beta_t\left(v_t-k_t^{\top}M_{\mathrm{in}}-\sum_{s<t}(k_t^{\top}k_s)e_s\right),
\]

\[
y_{t,j}=M_{\mathrm{in}}^{\top}q_{t,j}+\sum_{s\le t}(q_{t,j}^{\top}k_s)e_s.
\]

For fixed C and state sizes, full-sequence work is linear in T. Temporary query/write coefficients scale with number of queries times C^2, not T^2. Sequential decode can use the rank-one state update directly without any token-pair matrix.

The new direct-slot read path in003 also uses a weighted sum across eight slots (`soft_slot_reads`); it is not strictly indexed sparse access. The existing direct-slot path has hard forward addresses, but its tensor implementation expands slot histories and uses dense elementwise operations.

Calling the distributed recurrent operator attention-free may be conventional, but it does not prove the stronger requested property of no token-pair comparisons at all. An uncorrected outer-product memory with y=M^Tq also expands algebraically to a sum of query/key-weighted historical values. Simply renaming that operation does not create a distinct mechanism.

## 5. Proposed strictly indexed native memory operation

Retain COG's recurrent context and introduce a bounded addressable bank of N records. Per token, compute three functions with Q/K/V-like roles:

\[
q_t=f_Q(z_t,r_t),\quad k_t=f_K(z_t,r_t),\quad v_t=f_V(z_t,r_t).
\]

- Q identifies which record is needed.
- K identifies which record is being created or updated.
- V is the bounded payload to store.

Q and K must resolve a semantic identity consistently. The proposed read uses a discrete address function A and a constant-sized candidate set C(q), rather than a dot product with every memory key:

\[
i_t^r=A(q_t),\quad i_t^w=A(k_t),\quad y_t=\operatorname{gather}(S_{t-1},i_t^r).
\]

For an accepted write,

\[
S_t[i_t^w]=a_t\odot S_{t-1}[i_t^w]+b_t,\qquad S_t[j]=S_{t-1}[j]\ (j\ne i_t^w).
\]

Overwrite is a=0,b=v; retention is a=1,b=0; a bounded interpolation is also possible. Read-before-write is written above to make causality explicit; read-after-write is also valid if specified consistently. The token output can combine the recurrent context and a fixed small number of gathered records with the existing COG nonlinear computation.

There is no QK^T product, no softmax over token history or memory slots, and no sequence-length-growing token cache. Sparse indexed memory is a candidate native COG operation, not a claim that such indexing has already been learned.

## 6. Routing, collisions and validity cannot be omitted

A full N-way router costs O(dN), even if only one payload is subsequently gathered. To keep routing cost small, possibilities include b=ceil(log2N) learned address bits, a hierarchical router, or a fixed hash of an extracted canonical key. These have different trade-offs:

- Bit routing costs roughly O(db) arithmetic, but a wrong bit can select an unrelated slot.
- Hierarchical routing can execute O(logN) decisions, but parameters can still scale with N and branch decisions need training.
- Canonical key hashing is simple and stable for existing structured IDs such as file paths or task IDs; extracting the correct identity from arbitrary language remains a learned or parsed problem.

Two fixed hash candidates can limit collisions without comparing to every slot. Each inspected record needs identity metadata or a fingerprint, validity, a version and optionally protection/status flags. Reads must reject nonmatching identities rather than silently return the occupant. Writes update a matching record, use an empty candidate, or follow an explicit bounded eviction/rejection policy. A protected active goal must not be overwritten merely because a new key collides.

Two occupied candidates can cause failure even if other slots are empty. Bounded relocation trades additional probes for fewer such failures; unrestricted search would violate the promised access bound. A fingerprint reduces accidental aliases only under its stated hashing assumptions. Learned codes do not automatically have the collision guarantees of a uniform independent hash.

Learned continuous payload vectors are lossy. Indexed access alone does not guarantee exact verbatim storage or precise recovery of arbitrary strings. Exact fields may require bounded token/byte payloads or explicit typed values, whose cost must be counted.

## 7. Training sparse addresses is a real unresolved issue

An argmax-to-integer-gather operation has no ordinary gradient into the address decision. A dense straight-through mixture may supply a surrogate gradient, but can reintroduce all-slot training work and does not justify a sparse-training claim.

Options include supervised read/write address-consistency losses, event/identity supervision on structured tool records, or an explicitly tested sparse routing estimator. Controller correctness, identity extraction and value fidelity must be measured separately from an oracle-address memory operator. An operator that works with supplied addresses is not a trained agent that learns where and when to write.

The controller should be conditioned on recurrent task context and ownership/status, rather than the existing local five-token role signal alone. Training needs delayed objectives: later task success, correction handling, preservation of still-active constraints and avoidance of obsolete actions. Token loss can remain a regularizer for language compatibility.

## 8. Prefill and training trade-off

For known routing and coefficients, each slot follows an affine recurrence. Consecutive updates compose associatively:

\[
(a_2,b_2)\circ(a_1,b_1)=(a_2\odot a_1,\ a_2\odot b_1+b_2).
\]

A segmented scan groups updates to the same address while preserving their original time order. A read gathers the state at the most recent eligible update preceding its timestamp. This can avoid all token-pair matrices. Its actual cost includes address grouping, indexing and segmented-scan workspace; sorting costs must not be hidden. Stable counting/radix grouping may help with a fixed address range.

However, if address choice, collision resolution, eviction or write coefficients depend on the bank being updated, those decisions are recurrent. The simple parallel affine scan no longer describes the entire algorithm. Strict sequential processing is correct but may train slowly. The design must choose between predictable routing suitable for efficient scans and richer state-dependent control; it cannot claim both for free.

For fixed N, fixed maximum probe count P, payload width d_v and fixed number of read/write operations, memory access per token is O(P*d_v), and persistent payload state is O(N*d_v), plus metadata. Projection/router, recurrent computation and output vocabulary costs remain additional. Over T tokens, memory-operation work is O(T*P*d_v), with no global history pair table. Training activations still grow with unrolled length unless checkpointing/truncation changes the memory/compute trade-off. Full-state cloning at every step would also erase the intended sparse benefit.

## 9. Optional bounded graph traversal

Each record can carry a small fixed number of typed links to other record addresses, for example a task's prerequisite or the fact it supersedes. Following at most H hops through at most R selected links gives O(H*R*d_v) memory work per decision. Links need validity and version checks because addresses can be reused.

This offers a form of structured memory interaction without comparing every record to every other record. It does not establish graph reasoning or discovery of correct links. Learned link formation, horizon management, forgotten dependencies and collision behavior need explicit evaluation.

## 10. Claims justified now

The exact current-code interference mechanism, local controller horizon, chunked token-pair products and reset-at128 training scope are established by inspection. Strictly indexed reads/writes provide a mathematically clear route to bounded sparse memory access. Their semantic routing, learned write policy, efficient causal prefill and long-agent-task advantage remain open empirical questions.

The next evaluation should prioritize strict session success, current-goal/constraint preservation, latest-valid-fact accuracy, obsolete-action avoidance, interruption/resumption and cost per successful task under increasing delay and distractors. Capacity-overflow behavior must be reported explicitly. Perplexity alone cannot promote or reject this memory architecture.
