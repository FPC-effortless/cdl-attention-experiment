# Native COG routing alternatives: what changes and what does not

These functions change selection amplitudes and an optional training loss inside the existing grouped COG FFN. They do not insert another sequence architecture, alter carried-state dimensions, evaluate unselected FFN groups, or establish language/retrieval quality. Implementation 001 is retained unchanged.

`routing.py` exposes:

```python
route_scores(scores, active_groups,
             mode='selected_softmax',
             compute_auxiliary=False,
             coefficient_dtype=None)
# {'indices': tensor, 'coefficients': tensor, 'auxiliary': tensor or None}

soft_balance_loss(scores)  # Unweighted scalar training auxiliary
```

All leading dimensions are token/sample dimensions; the final dimension is the group count G. Sorting is stable, so exact ties prefer smaller indices. Finite scores are assumed. FP16/BF16 probabilities and auxiliary reductions use FP32. Returned coefficients default to the score dtype, or can explicitly match the FFN input dtype. The auxiliary is opt-in; it does not silently modify a loss or impose extra full-softmax work on the selected-softmax serving path.

## 1. Keep the hard sparse execution, distinguish its amplitudes

Let I be the indices of the K largest scores, f_i(z) the existing FFN contribution from group i, and b the single shared output bias. Both alternatives compute:

\[
F(z)=b+\sum_{i\in I}a_i f_i(z).
\]

Neither requires an unselected group projection. The dispatcher remains responsible for physically skipping those projections.

| Rule | Coefficients for selected groups | Uniform-score coefficient | Sum of coefficients |
|---|---|---:|---:|
| 001 selected softmax | \(a_i=G\,\operatorname{softmax}(\ell_I)_i\) | \(G/K\) | \(G\) |
| Alternative full softmax | \(a_i=G\,\operatorname{softmax}(\ell)_i\) | \(1\) | \(G\sum_{i\in I}p_i\), between K and G |

Full-softmax normalization uses all G router scores, not all G FFN outputs. At G=10 its extra normalization is small in operation count, but runtime and retained-tensor memory still require measurement. The mathematical change is larger than that cost difference: near uniform scores it replaces the selected branch gain of G/K with unit gain. That can reduce the amplification found in 001, while also reducing the number of summed contributions. It is not automatically a better approximation to the trained dense FFN.

Under the illustrative assumptions that group outputs are independent, zero-mean and have equal variance, the dense sum has variance G times one group's variance. At uniform scores the selected-softmax variance ratio is G/K; the full-softmax ratio is K/G. For G=10,K=2 these ratios are 5 and 0.2. Real trained groups can be correlated and have nonzero means, so neither calculation is a quality prediction or a residual-scale guarantee.

With nonuniform scores, even full softmax at K=G is generally not the unit-weight dense function. Exact dense compatibility remains the separate router-bypassing mode already checked in 001.

## 2. Router gradients: a real difference with a strict limitation

Within a region where the selected set I is fixed, define the contribution's local task derivative:

\[
c_i=\left(\frac{\partial L}{\partial F}\right)^T f_i(z).
\]

For selected softmax, s is normalized only over I:

\[
\frac{\partial L}{\partial\ell_j}=
G s_j\left(c_j-\sum_{i\in I}s_i c_i\right),\quad j\in I,
\qquad
\frac{\partial L}{\partial\ell_j}=0,\quad j\notin I.
\]

K=1 makes the selected coefficient equal to G for every input; its router-score derivative is identically zero. The compatible selected-softmax API continues to reject K=1.

For full softmax, let p normalize over all G scores and C=\(\sum_{i\in I}p_i c_i\):

\[
\frac{\partial L}{\partial\ell_j}
=G p_j\left(\mathbf{1}_{j\in I}c_j-C\right).
\]

Unselected logits now receive \(-Gp_j C\), and K=1 is generically differentiable. This repairs the selected-normalization zero-gradient identity. It **does not** evaluate or provide counterfactual task credit for an unselected group output. Its unselected-score derivative depends on the selected contributions and softmax denominator. The derivative of L with respect to an unselected group output, and hence its private FFN weights for this token, is still zero. Shared updates can change selections on future inputs; useful exploration is not guaranteed. Gradients can also vanish through zero task derivatives or saturated probabilities.

The tests separately verify nonzero unselected *score* gradients and zero unselected *group-output* gradients. These are different statements and must not be merged into a claim that all FFN groups learn from each token.

Both rules retain hard top-K identity selection. There is no derivative through discrete selection identities. At score crossings the forward contribution can change discontinuously; finite-difference tests intentionally stay away from those boundaries. No straight-through estimator is hidden in these functions.

## 3. An explicit balancing auxiliary, with a failing counterexample

For N tokens, let p_ng be full-softmax probabilities and \(q_g=N^{-1}\sum_n p_{ng}\). The opt-in statistic is:

\[
L_{\rm bal}=G\sum_g q_g^2-1.
\]

It ranges from zero to G−1 in exact arithmetic, with zero at uniform mean probabilities. Numerical roundoff can produce a tiny negative value; the implementation does not clip it and silently alter its derivative. The empty-token case is explicitly defined to return differentiable zero.

\[
\frac{\partial L_{\rm bal}}{\partial\ell_{nj}}
=\frac{2G}{N}p_{nj}
\left(q_j-\sum_gq_gp_{ng}\right).
\]

A caller must deliberately choose a coefficient eta and add `eta * auxiliary` to the task loss. No coefficient has been scientifically selected here. The auxiliary changes training gradients without changing token-local forward coefficients or requiring cross-token routing during inference.

**It does not guarantee balanced hard assignments.** An exact counterexample without score ties uses G=2,K=1,N=10. Nine tokens have probabilities (0.51,0.49); one has (0.41,0.59). Mean probabilities equal (0.5,0.5), so the auxiliary and its gradients are zero, yet hard assignments are 9:1. A second counterexample is uniform logits: stable tie-breaking selects the same first K groups for every token while the auxiliary remains zero.

Consequently, this soft statistic can be recorded and trained against, but it must be accompanied by actual hard selection counts. It cannot be presented as a routing-collapse fix. Near-uniform small logits can also coexist with strongly imbalanced top-K identities, making a small auxiliary misleading.

## 4. Optional continuity warmup — proposal, not implemented training

One way to avoid an immediate switch from a pretrained dense function to an untrained sparse function is:

\[
F_\lambda=(1-\lambda)F_{\rm dense}+\lambda F_{\rm sparse},
\qquad 0\le\lambda\le1.
\]

At lambda=0 the dense endpoint is recovered. For fixed inputs and weights the output changes continuously with lambda; this does not remove hard selection boundaries as router scores change. Router task gradients scale with lambda, so at lambda=0 the task supplies no sparse-router gradient. Unselected group weights still receive the dense component's factor (1−lambda) while lambda<1.

The dense contribution requires all group outputs until lambda=1. Shared group outputs could avoid calculating selected outputs twice, but warmup is not sparse compute. This proposal trades training cost for a controlled transition; it does not prove final quality preservation, and it has not been trained or benchmarked here. The same limitation applies to treating a short routing calibration as if it established a complete language-model result.

## 5. Verification and remaining decision

`test_routing.py` checks exact selected-mode compatibility with 001 at native FFN dimensions, analytic task derivatives, full-softmax finite differences including K=1, no counterfactual group-output credit, the auxiliary derivative, both hard-balance counterexamples, uniform amplitude rules, nonuniform K=G non-equivalence, low precision normalization, ties, empty inputs and invalid arguments. Results and source hashes are in `routing_test_results.json`.

These are CPU mathematical/engineering checks. No language training, optimizer updates, learned-balance evidence or quality claim is supplied by them. Full-softmax normalization is a concrete alternative for evaluation because it removes the K=1 normalization degeneracy and changes the uniform amplification. It must still be compared on quality, actual routing counts, residual statistics, memory and runtime. Keep it a separate switch from dispatch optimizations so function-changing effects are not confused with implementation speedups.
