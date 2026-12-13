# FACPA: mathematical specification and proof obligations

Status: proposed reference operator. The algebra below is exact; numerical and implementation claims require executable tests and independent replay.

## 1. State and dimensions

For one layer and batch item, let input x_t be in R^d; local q,k,v are in R^(H x d_h), with d=H d_h; entity and relation dictionaries K_E in R^(E x d_a), K_R in R^(R x d_a); content dictionary K_C in R^((ER) x d_a); and persistent values M_(t-1) in R^((ER) x d_v).

Persistent state is bounded by ER d_v values per layer, plus at most 2 H (W-1) d_h cached local K/V scalars for window W. The attended local window includes the current token and at most W-1 previous tokens.

## 2. Factorized address and content distributions

pE_t = softmax(W_E x_t K_E^T / sqrt(d_a)) in the E-simplex.
pR_t = softmax(W_R x_t K_R^T / sqrt(d_a)) in the R-simplex.

The joint address distribution is the outer product, flattened in row-major order:
a_t[iR+j] = pE_t[i] pR_t[j].

Thus a_t >= 0 and sum_s a_t[s] = (sum_i pE_t[i])(sum_j pR_t[j]) = 1.

The content route is independent:
c_t = softmax(W_C x_t K_C^T / sqrt(d_a)) in the ER-simplex.

A confidence estimator sees peak probability and normalized entropy:
g_t = sigmoid(f_theta[max(a_t), H(a_t)/log(ER), max(c_t), H(c_t)/log(ER)]) in (0,1).

The read distribution is a convex mixture:
pi_t = g_t a_t + (1-g_t)c_t,
r_t = pi_t^T M_(t-1) in R^d_v.

This is not a hard top-k selector. Both routes remain differentiable.

## 3. Separate write path

Let u_t = W_U x_t in R^d_v and eta_t = sigmoid(w_eta^T x_t + b_eta) in (0,1).
The write distribution is a_t, not pi_t:
alpha_(t,s) = eta_t a_t[s] in [0,1],
M_t[s] = (1-alpha_(t,s)) M_(t-1)[s] + alpha_(t,s)u_t.

The token reads M_(t-1), emits its output, and only then commits M_t. The current write cannot affect its own persistent read. Local attention includes a learned per-head relative-distance bias over distances 0 through W-1; the cache stores only the W-1 previous tokens. Content fallback can retrieve a slot but cannot redirect the write to a content-only match.

## 4. Exact properties

### Lemma 1 — normalized read distribution

If pE, pR and c are softmax distributions and g is in [0,1], then a, c and pi are probability distributions.

Proof. Softmax entries are nonnegative and sum to one. The outer product satisfies sum_(i,j) pE_i pR_j = (sum_i pE_i)(sum_j pR_j)=1. A convex combination of two normalized nonnegative vectors is normalized: sum_s pi_s = g+(1-g)=1. QED.

### Lemma 2 — bounded slot update

For every slot s, M_t[s] lies on the line segment joining M_(t-1)[s] and u_t, because alpha_(t,s) is in [0,1]. Hence
||M_t[s]|| <= (1-alpha_(t,s))||M_(t-1)[s]|| + alpha_(t,s)||u_t||
<= max(||M_(t-1)[s]||,||u_t||).

The state cannot grow in norm from this update alone beyond the largest previous slot or write-target norm. This is a per-update bound, not a guarantee that repeated writes preserve old facts.

### Lemma 3 — no-write identity

If eta_t=0, then M_t=M_(t-1) exactly. This provides an exact protected/no-op control. For finite real logits, sigmoid is strictly between zero and one; exact zero is a boundary intervention or limiting value, not a typical finite-logit output.

### Lemma 4 — causal state

Assume M_0 is independent of the input sequence. If M_t=U(M_(t-1),x_t) and output y_t=F(x_(<=t),M_(t-1)), then y_t is a function only of x_(<=t).

Proof by induction: M_0 is input-independent; if M_(t-1) depends only on x_(<t), then both M_(t-1) and the causal local-attention cache used for y_t depend only on x_(<=t). The update then makes M_t depend only on x_(<=t). QED.

## 5. Complexity

Per token, factorized address scoring costs O((E+R)d_a); content scoring costs O(ER d_a); reading and writing persistent values costs O(ER d_v); local attention costs O(H W d_h), including the current token and at most W-1 cached past tokens. Thus the reference implementation is linear in sequence length for fixed E,R,W, but its per-token persistent-memory work scales with ER. The Python token loop is a correctness reference, not an optimized GPU implementation.

Full causal attention remains O(T^2 d) prefill and O(T d) history scan per generated token absent kernel/cache optimizations. FACPA does not claim to reproduce full attention's exact token-level retrieval: it retrieves a compressed learned state.

## 6. Known limitations and required refinements

1. Soft address writes can distribute one event over multiple slots and cause interference. This avoids hard-write language regressions but may weaken identity isolation.
2. Factorized addressing inherits product-key-style collision and compositionality risks. Learned factors are not guaranteed to correspond to human-interpretable entities or relations.
3. The content dictionary is learned and fixed during an inference session; only slot values are updated online.
4. The write gate is scalar per token. Channel-wise erase/write gates are excluded because Gated DeltaNet-2 already studies that axis.
5. The output combines local attention and persistent retrieval. It is a memory-augmented attention layer, not a proof that attention can be replaced.
6. Numerical stability, mixed-precision parity, backward correctness, chunked training, and long-horizon gradient policy remain empirical obligations.

## 7. Machine-checkable claims

proofs/Basic.lean is intended to formalize convex-mixture normalization, convex-update bounds, and the no-write identity. It is not a proof until it compiles in a pinned Lean/Mathlib toolchain. Unit tests are not general theorems.
