# Indexed memory operator: mathematical reference, not a trained agent

This operator implements the proposed separation between a per-token write address, payload, and read address. The addresses are supplied integers. It does not learn which facts to remember, extract entities from language, or decide an agent's next action.

For memory `M[B,S,D]`, write address `a_t`, payload `v_t`, and strength `beta_t`:

\[
M_t[a_t]=(1-\beta_t)M_{t-1}[a_t]+\beta_t v_t,
\qquad M_t[s]=M_{t-1}[s]\quad(s\ne a_t).
\]

A write address of -1 skips the update. A read address `r_t,j` retrieves `M_t[r_t,j]`, including the current token's write. There are no similarities between a query and token keys, no normalization over tokens or slots, and no token-to-token score matrix. Two different physical addresses are isolated from each other's writes; two facts assigned the same address are not protected from one another.

Three implementations share this recurrence:

- `serial_indexed_memory`: a simple differentiable serial oracle. Python lists hold the current row references instead of cloning the entire table at each token. It is not a fast decoder.
- `decode_indexed_memory_`: inference-only one-token gather/scatter. It mutates only selected write rows and directly gathers selected reads. It must run under `no_grad`/`inference_mode`; callers must copy state before branching a session. This is an unfused PyTorch reference, not a hardware speed claim.
- `scan_indexed_memory`: prefill for supplied routes. Actual write events are sorted by batch, address and time. An address-segmented affine prefix scan produces the memory value after each write. Binary searches find each read's latest causal write; reads before the first write use the initial row. Only the last write to each address enters the returned state.

For affine updates, composition is associative:

\[
(A_2,b_2)\circ(A_1,b_1)=(A_2A_1,\ b_2+A_2b_1).
\]

The implementation uses scalar retention `A=1-beta` and vector `b=beta*v`. Group boundaries prevent a scan from crossing memory addresses. It never allocates a `[B,T,S,D]` state history or a token-pair matrix.

## Honest resource accounting

Persistent payload storage is `B*S*D*sizeof(dtype)` and does not depend on history length. For example, one 64x32 FP32 bank is 8,192 bytes of payload; ownership, validity, task identity, versions, graph links and other metadata are additional and are **not implemented by this primitive**.

With W actual writes across B sequences, T steps, R reads per step, and width D, the current prefill prototype performs comparison sorting, an `O(W log W D)` Hillis-Steele segmented scan, `O(BTR log W)` binary-search lookup, `O(BTRD)` output formation and `O(BSD)` final-state allocation. PyTorch autograd can retain `O(W log W D)` scan intermediates. This is not constant-memory training. A work-efficient custom segmented kernel is a possible optimization, not implemented evidence.

The one-token inference function performs selected-row payload work `O(BD + BRD)` and retains the same state object, apart from address validation/indexing overhead. The reference validator converts reduction results to Python booleans, which can synchronize a CUDA device with the host; the serial oracle also extracts integer addresses to Python. Those choices favor transparent correctness and would need attention in a serving kernel. This excludes the costs of producing the addresses, payloads and gates. It does not claim an optimized GPU implementation, latency advantage, or reduced weight/optimizer memory.

## Conditions and limitations

- Routes must be known before the parallel prefill call. A controller whose next address depends on this same memory's newly read content requires causal scheduling; this scan cannot remove that dependency.
- Integer addresses have no gradients. Beta, payloads and initial state do have gradients. Learning reliable task/entity addresses is unresolved and must be evaluated separately.
- Writes to a row persist without unrelated-row decay, but allocation collisions, incorrect writes and overwrites still lose information. This primitive has no ownership check, confidence, refusal policy, protected goal row, deletion tombstone or graph-link generation check.
- A missing/unwritten row returns its initialized value. Distinguishing unknown from a legitimate zero requires validity metadata.
- The fixed budget limits the number and detail of retained facts. No claim of unlimited history recall follows from bounded state.
- This has not replaced any component of the trained COG-040 checkpoint and has received no training. It does not establish long-agent-task capability or success rates.

## Engineering verification

Run `python test_indexed_memory.py` with PyTorch installed. The accompanying JSON/log records exact runtime, passing methods and numerical errors. Checks cover a hand-computed update/overwrite example, unchanged rows, inclusive reads, no-write and empty sequences, direct decode ownership, 12 random-route forward/continuous-gradient cases, finite-difference gradients, and a 4,096-step-per-sequence split-stream check.

The engineering check uses supplied addresses and random finite payloads. These are operator correctness tests, not a memory-learning benchmark or agent experiment.
