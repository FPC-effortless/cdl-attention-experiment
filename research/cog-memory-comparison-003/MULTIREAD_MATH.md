# Multiple native COG reads with one unchanged write recurrence

For one chunk, let the incoming associative state be \(M_0\), keys \(k_t\), payloads \(v_t\) and strengths \(\beta_t\). The original recurrence is:

\[
e_t=\beta_t(v_t-k_t^TM_{t-1}),\qquad
M_t=M_{t-1}+k_te_t^T.
\]

Expanding the state in the first equation gives:

\[
e_t+\beta_t\sum_{s<t}(k_t^Tk_s)e_s
=\beta_t(v_t-k_t^TM_0).
\]

The unit-diagonal lower-triangular system is exactly the source COG chunk solve. It is independent of the read queries. Its solution supplies all within-chunk corrections. For any number J of queries per token:

\[
b_{t,j}=q_{t,j}^TM_0+
\sum_{s\le t}(q_{t,j}^Tk_s)e_s,
\qquad
M_{\rm end}=M_0+\sum_t k_te_t^T.
\]

This is an **inclusive** read: the query at position t uses the state after the current-token write, which is appropriate for predicting token t+1. Future-token writes are excluded by the lower-triangular time mask. More queries neither repeat writes nor change the final memory state.

`delta_multi(k,v,q,beta,state,chunk=32)` expects query shape `[batch,time,queries,address]` and returns `[batch,time,queries,value]` plus one final state. It transposes queries before masking so that the final two matrix dimensions are time/time, not query/time. The original query can be included as query zero alongside new ones. Query zero then supplies the original read path, and the other queries supply the temporary comparison table.

The function does not normalize keys/queries or insert read/write gates. Those remain explicit caller decisions. Normalized keys may matter to stability and memory semantics, but the chunk algebra does not require normalization. The routine does not add parameters, modify persistent state dimensions, detach autograd, or pool the separate readouts.

The direct-slot helper `soft_slot_reads(slot_history,addresses)` computes:

\[
b^S_{t,j}=\sum_{a=1}^8 p_{t,j,a}\,S_t[a,:].
\]

The caller must supply the inclusive-causal slot sequence already computed by COG and typically obtains p through a token-local softmax. Mapping the resulting 8-dimensional payloads to comparison width 32 belongs to an explicit learned projection outside this helper.

## Memory and execution implications

The implementation carries one associative matrix between chunks. It never constructs a `[batch,time,24,32]` history of matrices. The chunk read coefficients instead have shape `[batch,queries,chunk,chunk]`, and the returned read table has `[batch,time,queries,32]`.

At fixed chunk size C=32, address width N=24 and value width V=32, a J-query read stage stores O(BJC²) coefficients per active chunk and O(BTJV) output payloads. Training can retain intermediates from every chunk for backward; this is not constant training-memory usage. Query generation, comparison-network activations, the existing direct-slot history and autograd metadata are additional costs.

The source write solve is computed once per chunk. The read stage includes both incoming-state products and within-chunk correction products, so quoting only JNV MACs per token describes sequential matrix reads, not the full chunked implementation cost. A serial single-token decode uses no large time/time coefficient matrix. No speed or GPU-memory claim follows from this algebra alone.

## Verification

`test_multiread.py` passed seven test methods. Sixteen native-dimension forward/gradient cases compare the implementation with an independent token-by-token recurrence in FP32/FP64, including lengths around chunk boundaries, four simultaneous queries, chunk size seven, incoming nonzero state and lengths through 129. Every input is differentiated: keys, values, queries, write strengths and initial memory.

Further checks compare query zero to the original single-query source, verify final-state bitwise independence from query values/count, compare singleton streaming with chunk execution, perturb future tokens, run finite-difference gradcheck, compare soft slot-read gradients to an explicit sum, and validate empty/invalid shapes. An autograd saved-tensor trace does not contain a full per-token associative state sequence. That trace is a structural check, not a process-peak-memory measurement.

These are mathematical/engineering checks only: no model training, language-quality evaluation, architecture-superiority claim or throughput benchmark was performed here. Results, source hashes and the log are preserved alongside the implementation.
