# Independent review: native COG grouped feedforward implementation

Scope: source inspection and independent mathematical interpretation of the supplied engineering receipts. The reviewer did not rerun training or the checkpoint validation. No scientific fit or optimizer update is reported in `checkpoint_validation.json`.

Reviewed source SHA-256: `f3b37180cf75663d34a2d22ffc07f8410b7d7473ec581bca28091f9840feacd1` (`grouped_ffn.py`). Reviewed checkpoint-validation receipt SHA-256: `960ebc8316c7f6d71cb6a1c24e66e9a1db7d355550b6de7dc800c62095a97ce7`.

## Finding

This is a native COG modification: it partitions the existing 1,690-coordinate Linear–GELU–Linear feedforward operation into ten groups of 169 and optionally dispatches only selected token/group pairs. It adds a small router, not Transformer attention, Mamba layers, BDH layers, additional recurrent banks, or a separate model branch. The original COG recurrent operations and carried-state layout remain in place. This implementation does not yet implement the proposed contextual slot routing, simultaneous memory reads, or sparse associative-row access.

The engineering evidence supports a faithful dense execution path and a functioning, function-changing sparse path. It does not establish that sparse COG retains language quality or runs faster.

## Dense compatibility and sparse conversion

The source correctly partitions the first projection's rows and second projection's columns, preserves GELU and its approximation mode, retains the corresponding first-layer biases, and adds the second-layer bias exactly once. `dense` and `all_groups` bypass the router. Routed mode with K equal to ten is still generally different because its learned coefficients need not equal one.

The seed-8242 checkpoint fixture contains 137 deterministic synthetic vocabulary IDs; it is not a TinyStories quality evaluation. The receipt records:

| Mode | Maximum logit difference from original | Interpretation |
|---|---:|---|
| Grouped dense | 0 | Exact agreement on this fixture; reported backbone-gradient error is also zero |
| All groups | 0.0000114441 | Small floating-point differences from regrouped computation; reported maximum absolute backbone-gradient difference is 0.000427246, so gradient equality is not bitwise |
| Sparse, K=2 | 18.6597 | Large functional change after untrained routing conversion |
| Sparse, K=5 | 9.24612 | Large functional change after untrained routing conversion |

The large sparse differences rule out describing the conversion as exactly preserving the checkpoint's function. They do not, by themselves, quantify perplexity degradation or prove that a trained sparse model cannot work. Fine-tuning or training followed by held-out evaluation is necessary. Streaming/restoration checks compare each mode with itself; they are not sparse-versus-dense quality equivalence tests.

All modes retain 8,736 logical carried-state bytes on the fixture. Actual unique backing storage is 12,832 bytes here, showing why logical state size must not be substituted for runtime allocation. Sparse FP32 prefix differences are on the order of a few millionths; their FP64 counterparts are about 1e-14. These receipts do not support calling the sparse path mathematically noncausal.

## Router gradients and initial imbalance

For a fixed selected set I, let f_j be a group's projected output, p_j the softmax over the selected logits z, G=10, and f_bar=sum(p_j f_j). The routed output and its partial derivative are

\[
y=b_2+G\sum_{j\in I}p_jf_j,
\qquad
\frac{\partial y}{\partial z_j}=G p_j(f_j-\bar f),\quad j\in I.
\]

For unselected logits this task-gradient path is zero; changes in the discrete selected set are not differentiated. K>=2 avoids the identically constant top-1 coefficient, but selected gradients can still vanish when outputs coincide or probabilities saturate. The receipt's nonzero router-gradient norms establish a gradient path on the fixture, not stable learning or useful routing.

The untrained K=2 router already has substantial imbalance: the two most selected groups receive 236/274 selections (86.13%) in block one and 232/274 (84.67%) in block two. Three groups in block one and two in block two are never selected on these 137 tokens. This is initial imbalance, not evidence of collapse caused by training. It warrants monitoring selection coverage and testing router initialization/exploration or a separately specified auxiliary objective.

At uniform selected logits, each executed group has gain G/K. Keeping the sum of coefficients fixed does not preserve output variance. Under the illustrative assumption of independent, zero-mean, equal-variance group outputs, variance is G/K times that of the original dense sum: five times for K=2 and twice for K=5. Real trained groups need not satisfy that assumption. Actual residual and gradient statistics should be measured; the gain is not a universal scale correction.

## Memory, parallelism and implementation limits

All group weights remain allocated. Parameter count rises from 3,745,866 to 3,747,166, adding 1,300 router parameters across two blocks. Grouped parameters and ordinary dense optimizer moments do not shrink merely because some slices are inactive. Existing optimizer state also needs an explicit layout/identity mapping for an equivalent training resume; weight copying alone does not provide one.

The FFN remains token-local: routing and group projections can process many prefill/training tokens together without introducing a recurrence across tokens. The existing COG scans are unchanged. The reference's group loop, stable sorting, `nonzero`, gathers and `index_add` nevertheless impose dispatch and temporary-buffer costs; GPU `nonzero` can synchronize. Whole-model speed depends additionally on the unchanged vocabulary projection, recurrent computation, batch shape and backend.

The supplied operator receipt reports eleven passing engineering tests, including a masked-dense routed oracle and finite-difference router checks on stable support. Those are appropriate correctness evidence. They are not hardware-efficiency evidence. No `cpu_benchmark.json` existed when this review was written, and this review makes no runtime finding. CPU and GPU measurements, language evaluation, routing robustness, and a trained sparse checkpoint remain separate gates.
