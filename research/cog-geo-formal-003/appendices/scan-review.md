# Affine scan: exactness, complexity, and stability

## 1. Affine summaries form a monoid

Let the state space be a finite-dimensional vector space over \(\mathbb R\) or \(\mathbb C\), and let an affine map be represented by a pair \((A,b)\), acting as
\[
F_{(A,b)}(s)=As+b.
\]
Define the ordered composition operation
\[
(A_2,b_2)\star(A_1,b_1)
  := (A_2A_1,\;A_2b_1+b_2),
\]
so that the right operand is applied first. Then
\[
F_{(A_2,b_2)\star(A_1,b_1)}=F_{(A_2,b_2)}\circ F_{(A_1,b_1)}.
\]

**Associativity.** For three pairs \(X_i=(A_i,b_i)\), either parenthesization has linear component \(A_3A_2A_1\) and offset \(A_3A_2b_1+A_3b_2+b_3\). Thus \((X_3\star X_2)\star X_1=X_3\star(X_2\star X_1)\). The identity is \(e=(I,0)\). This is also immediate from associativity of function composition, with the explicit formula fixing the order convention.

For recurrences \(s_t=A_ts_{t-1}+b_t\), set \(X_t=(A_t,b_t)\). The inclusive prefix
\[
X_{t:1}=X_t\star X_{t-1}\star\cdots\star X_1=(M_t,c_t)
\]
satisfies \(s_t=M_ts_0+c_t\). The recurrence follows by induction: for \(t=1\) this is the definition; if true at \(t-1\), then \(s_t=A_t(M_{t-1}s_0+c_{t-1})+b_t\), exactly the composition formula.

## 2. Parallel-prefix result and its scope

For any associative operation with identity and constant-cost combine, all inclusive prefixes of \(T\) elements can be computed with \(O(T)\) combines and \(O(\log T)\) parallel depth (span), using a balanced upsweep/downsweep prefix algorithm. Applying each resulting prefix to \(s_0\) adds \(O(T)\) work and constant depth when the state dimension is fixed. Therefore the recurrence has \(O(T)\) work and \(O(\log T)\) depth **when each summary and combine has bounded cost independent of \(T\)**. The bounds are in arithmetic operations; they do not assert lower wall-clock latency or include device communication and memory costs.

Examples with compact summaries:

* Scalar slot: \(P_t=(1-w_t)P_{t-1}+w_tv_t\), with \(X_t=(1-w_t,w_tv_t)\). A combine takes constant arithmetic.
* Scalar complex temporal state: \(J_t=(1-w_t)e^{i\theta_t}J_{t-1}+w_tL_t\), with \(X_t=((1-w_t)e^{i\theta_t},w_tL_t)\). A combine takes constant complex arithmetic. If \(L_t\) is a fixed-width vector, the offset combine costs proportional to that width.
* A fixed number of independent scalar/complex channels has the same asymptotic bounds, with constants proportional to channel count.

The phrase “linear-time scan” must specify representation. For general dense \(d\times d\) matrices stored explicitly, each combine costs \(O(d^3)\) (or the applicable matrix multiplication cost), so the work is \(O(Td^3)\), not dimension-free \(O(T)\). The offsets add matrix-vector work. The depth is \(O(\log T)\) combines, each with the cost/depth of matrix multiplication. Dense composition can also destroy sparsity or other compact structure. A claimed \(O(T)\) bound is valid for scalar/diagonal fixed-width representations or another explicitly closed, constant-cost representation, not arbitrary dense blocks.

## 3. Chunking and streaming are equivalent in exact arithmetic

For a consecutive chunk \(p+1,\ldots,q\), define its summary
\[
C_{q:p}=X_q\star\cdots\star X_{p+1}=(M,c).
\]
Applying it to the entering state gives \(s_q=Ms_p+c\). If chunks are adjacent, the summary of their concatenation is the later chunk summary composed with the earlier chunk summary. Associativity therefore makes any chunk partition produce the same total summary as the elementwise recurrence. More strongly, every within-chunk prefix is the same ordered composition as in the unchunked recurrence, so all intermediate states agree.

A streaming implementation that reads \((A_t,b_t)\) in order and applies each map has the same outputs by the recurrence induction above. It has \(O(T)\) work and \(O(T)\) sequential depth. A parallel chunk implementation can summarize chunks, scan the chunk summaries, then compute local prefixes from the chunk-entry states; this preserves exact outputs and can reduce depth when chunks and local work are parallelized. These are mathematical equalities, not bitwise floating-point equalities.

## 4. Diagonal/complex coefficients versus dense or state-dependent blocks

Diagonal matrices compose elementwise, remain diagonal, and have a fixed-size-per-coordinate representation; they support the scan with cost linear in the number of coordinates per combine. Scalar complex multipliers are a one-coordinate instance. Complex multiplication is commutative, but commutativity is not required: affine summaries remain associative even when their linear parts do not commute. The order in \(A_t\cdots A_1\) must still be preserved, and the offsets generally make affine-map composition noncommutative even for scalar coefficients.

Dense blocks are also associative under the same rule, but noncommutativity prevents reordering and dense representation carries dimension-dependent combine cost. Associativity alone does not imply a cheap scan.

The coefficients may depend on the input sequence (for example, gates computed from the observed token at time \(t\)) provided all \(A_t,b_t\) are available without evaluating the evolving scanned state. If a gate is \(w_t=g(s_{t-1},x_t)\), then the update is generally nonlinear as a function of \(s_{t-1}\), and the affine pair for step \(t\) cannot be precomputed independently of the preceding prefix. One can formally compose general functions associatively, but their composed representation need not stay fixed-size or admit constant-cost composition; this does not establish the stated efficient scan.

Likewise, layers whose coefficients depend on a previously computed layer's full sequence can be scanned layer by layer after that sequence is available, with layer-to-layer dependency depth. They cannot be treated as independent simultaneous scans. A bus carrying state-dependent feedback between layers can break affine closure or introduce coupled recurrences; a separate compact joint-state derivation is needed before claiming the same complexity.

## 5. Norm and perturbation bounds

Use a submultiplicative induced norm. Write \(\Phi_{t:k}=A_tA_{t-1}\cdots A_k\), with an empty product equal to \(I\). Then
\[
 s_t=\Phi_{t:1}s_0+\sum_{k=1}^t\Phi_{t:k+1}b_k,
\]
and hence
\[
\|s_t\|\le \|\Phi_{t:1}\|\|s_0\|+\sum_{k=1}^t\|\Phi_{t:k+1}\|\|b_k\|.
\]
If \(\|A_j\|\le\rho_j\), each product is at most the corresponding product of \(\rho_j\). In particular, if \(\rho_j\le1\), initial-state perturbations are nonexpansive and additive perturbations accumulate at most additively:
\[
\|s_t-\tilde s_t\|\le \|s_0-\tilde s_0\|+\sum_{k=1}^t\|b_k-\tilde b_k\|
\]
when the two systems share the same \(A_k\) and \(\|A_k\|\le1\).

For coefficient perturbations, let the computed recurrence be \(\tilde s_t=\tilde A_t\tilde s_{t-1}+\tilde b_t\), and define \(e_t=\tilde s_t-s_t\). Direct subtraction gives
\[
e_t=\tilde A_te_{t-1}+ (\tilde A_t-A_t)s_{t-1}+ (\tilde b_t-b_t).
\]
If \(\|\tilde A_t\|\le\tilde\rho_t\), iteration yields
\[
\|e_t\|\le \Big(\prod_{j=1}^t\tilde\rho_j\Big)\|e_0\|
+\sum_{k=1}^t\Big(\prod_{j=k+1}^t\tilde\rho_j\Big)
\left(\|\tilde A_k-A_k\|\,\|s_{k-1}\|+\|\tilde b_k-b_k\|\right).
\]
This is a deterministic forward-error bound; it does not require normal matrices. For slot weights \(w_t\in[0,1]\), \(|1-w_t|\le1\). For the temporal scalar coefficient with real \(\theta_t\), \(|(1-w_t)e^{i\theta_t}|=|1-w_t|\le1\). Thus these homogeneous scalar transitions are nonexpansive; additive-input and coefficient errors are bounded by the displayed formula. If weights fall outside this range, or dense matrices have norms above one, errors can grow according to the products.

## 6. Floating-point qualification

The associativity proof is over exact real or complex arithmetic. Floating-point addition and multiplication are not associative, so a tree scan and a left-to-right recurrence can return different rounded values even with identical inputs. Under the usual model (unit roundoff \(u\), no overflow/underflow, and well-behaved elementary operations), each implementation can be analyzed by charging rounding errors to its arithmetic operations and propagating them with the product bounds above. The two execution orders have different rounding-error patterns; cancellation, conditioning, and long products can make their outputs differ materially. Thus the scan is algebraically equivalent and admits standard finite-precision error analysis, but bitwise equality or unconditional numerical stability does not follow from associativity alone.
