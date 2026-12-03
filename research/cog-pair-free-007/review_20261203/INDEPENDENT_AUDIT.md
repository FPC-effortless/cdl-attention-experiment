# Independent audit of COG007 operator experiment

Outcome: no launch-blocking correctness defect found in the frozen operator payload. This is an engineering and mathematical audit, not a GPU result or learned-memory result. No source changes, optimizer updates, model fits, external submission, or future agent-panel observations were performed by this reviewer.

## Executed verification

- Decoded `launch/run.py` through Python AST literal extraction, without executing the launcher. Its compressed payload SHA-256 is `7d0eeb604352c3cbf8fb5f15330f87d110957af74f3fe851dc35d2239e66b515`.
- All four embedded source files match the restored source bytes exactly, including the corrected returned-state backing-storage measurements.
- Independently exercised nine new FP64 CPU comparisons with seeds 84900–84902, sequence lengths 2, 65, and 97, different feature widths, gate endpoints zero/one, and affine chunk sizes 7 and 32. Compared outputs, final states, and all five input gradients against the original native operator. All passed; maximum absolute discrepancy was `4.618527782440651e-14`.
- Verification used Torch 2.15.0+cpu. CUDA was unavailable locally; these checks do not substitute for the launcher's CUDA parity gate.

Reproduce with `/tmp/cog003_status_venv/bin/python cog_pair_free_007/review_20261203/audit.py`. Full results and byte hashes are in `VERIFICATION.json`.

## Mathematical finding

For state M with shape K by V, the serial implementation computes

`M_t = (I - beta_t k_t k_t^T) M_(t-1) + beta_t k_t v_t^T`, followed by `y_t = q_t^T M_t`.

The affine implementation composes these feature-space maps in causal order. Its matrices are K by K; it does not form token-by-token similarity matrices. The native triangular solve computes the same recurrence using local token Gram matrices. Removing those matrices changes the implementation, not the learned operator's mathematical expressivity. Feature-map composition introduces dense feature-matrix multiplication and additional intermediate storage, so pair-free computation alone does not imply cheaper training or prefill.

The indexed arm is exactly the one-hot-key/one-hot-query specialization with supplied integer addresses. It tests row updates and direct reads. It does not test a learned routing mechanism, route gradients, arbitrary dense keys, or memory-dependent routing across a whole prefill. It must remain separate from the three equivalent dense arms when interpreting quality or speed.

## Measurement interpretation

The runner synchronizes before measurement and after the final CUDA event, uses three warmups and five recorded repetitions, resets peak allocated memory, clears leaf gradients between backward trials, and retains the complete raw timing samples. Decode carries state across 128 steps. State logical bytes and directly retained backing storage are reported separately. These choices are appropriate for a bounded reference-implementation experiment.

Two qualifications should accompany the results:

1. The indexed prefill calls `_validate` from `indexed_memory.py`, whose three Python boolean conversions of CUDA value checks force host synchronization. It also includes sorting and a generic segmented scan. The dense methods have different validation work, while indexed in-place decode omits those value checks. Results therefore measure the exact supplied implementations; they cannot establish a fundamental performance limit or a fused-kernel ranking. Do not silently remove checks from this frozen run; a later kernel comparison should standardize validation explicitly.
2. Method order is fixed and each cell has five samples. Large performance differences can motivate engineering work, but small differences are not robust architecture rankings. Timing includes Python orchestration and excludes projections, learned routing, model layers, full agent behavior, and context-management costs. Allocation increments exclude the live fixture baseline; they are not full-model memory use.

An outer launcher status of `measurement_process_returned` is not by itself success: inspect `measurements/RESULTS.json` for `complete=true`, 40 completed cells, and the CUDA parity result. Deadline, OOM, or interrupted panels must retain their incomplete/failed status.
