# Mathematical guarantees and limits

These proofs concern the equations in `SPECIFICATION.md`, in exact real or complex arithmetic unless stated otherwise. "Paper proof" means the argument below, not a proof-assistant certificate. `formal/Core.lean` checks the explicitly mapped algebraic subset; executable examples are a third, separate evidence class. Nothing here proves that learned routes are correct or that floating-point model code refines every equation.

## A. Scan, causality and state

### A1. Ordered affine composition

For $X=(A,b)$ acting by $X(s)=As+b$, define

$$X_2\star X_1=(A_2A_1,A_2b_1+b_2).$$

Then $(X_3\star X_2)\star X_1=X_3\star(X_2\star X_1)$, with identity $(I,0)$, and $(X_2\star X_1)(s)=X_2(X_1(s))$.

**Proof.** Both parenthesizations have linear part $A_3A_2A_1$ and offset $A_3A_2b_1+A_3b_2+b_3$. Distributivity and associativity suffice; $A_i$ need not commute. Identity and action follow by substitution. This is standard affine-map algebra, not a novelty claim. The generic laws and their consequences are checked in Lean under explicit algebraic hypotheses.

### A2. Prefix, chunk and restoration equivalence

For $s_t=A_ts_{t-1}+b_t$, let $(M_t,c_t)=X_t\star\cdots\star X_1$. Then $s_t=M_ts_0+c_t$. Any grouping into consecutive chunks preserves every corresponding prefix state. Saving the complete state and restoring the same transition system preserves continuation.

**Proof.** Induct on $t$, substituting the induction hypothesis into $A_ts_{t-1}+b_t$. A chunk is a consecutive composition; A1 permits reparenthesization while preserving order. Restoration follows from determinism and induction on the remaining inputs. Complete state includes local tails, clocks, stochastic-generator state when used, and relevant control fields. Equal checkpoint tensors with different model weights are not covered. Floating-point reparenthesization need not be bitwise equal.

### A3. Causality and noninterference from future inputs

Under the legal dependencies in the specification, output $y_t$ depends only on $x_{1:t}$ and initial state. Modifying $x_{t+1:T}$ cannot change $y_{1:t}$.

**Proof.** In the first layer, local features use only the current and previous positions. Its transition coefficients and read route inherit that property; the prior state depends only on earlier coefficients by A2. Induct first over time for a layer, then over layers. Same-position normalization and channel maps preserve the property. A read-before-write route uses $s_{t-1}$ but can still use current $h_t$; it is causal without being independent of current input.

### A4. Work and span of the recurrence

If each affine summary has $D$ scalar coordinates and composition costs $O(D)$, a work-efficient ordered prefix algorithm costs $O(TD)$ arithmetic and $O(\log T)$ combine stages. Sequential processing costs $O(TD)$ work and $O(T)$ stages.

**Proof.** Pair adjacent maps. Recursively scan the $\lfloor T/2\rfloor$ pair summaries. Reconstruct each intervening prefix with at most one extra composition; append an odd tail similarly. Thus $W(T)\le W(\lfloor T/2\rfloor)+cTD=O(TD)$ and stage count $S(T)\le S(\lfloor T/2\rfloor)+c=O(\log T)$. A balanced implementation that offsets all members of every right subtree instead has $O(T\log T)$ work; associativity alone does not certify a work-efficient implementation. Materializing all prefixes may cost $O(TD)$ memory. It is the inference carry, not arbitrary training storage, that is constant in $T$.

### A5. Preconditions for parallel training

A1-A4 give an efficient prefix computation only when the maps $X_t$ can be constructed without first evaluating the same unknown prefix states, and their representation is closed at the claimed cost.

**Proof and counterexample.** If $A_t=A(h_t)$, coefficients are known after that layer's input sequence is available. If instead a scalar gate is $A(s)=s$ and $b=0$, the transition is $s\mapsto s^2$, not an affine map with a fixed coefficient. Function composition remains associative, but compositions can have exponentially growing polynomial degree; no fixed-size affine summary follows. Some state-dependent expressions simplify to affine maps, so state dependence is a warning requiring a derivation, not a universal impossibility theorem. A generic memory-aware nonlinear write gate and an upper-to-lower delayed bus are outside the base scan result. Reading an old value linearly is not itself a problem: the residual correction $P\leftarrow P+\eta(v-P)$ is exactly the affine convex update when $\eta$ is input-derived.

### A6. Bounded carried-state dimension

The specified base state, before any optional additional control fields, has $D=L[(k-1)d+S(d_v+1+2F+2Fr)+q]$ real components. At fixed finite precision it occupies a constant number of bits relative to $T$.

**Proof.** Count each listed tensor and count each complex number twice. Transitions replace these tensors without adding sequence positions. Read-only inference that retains no growing computation graph therefore carries exactly the stated shapes. Model parameters and temporary workspaces must be accounted for separately. Storing an ever-growing exact timestamp violates a fixed-bit interpretation even if it occupies one abstract scalar.

## B. Preservation, correction and routing

For one slot define $a_i=1-w_i$, $\alpha_{i:t}=w_i\prod_{u=i+1}^t a_u$, and $\beta_t=\prod_{u=1}^t a_u$.

### B1. Unrolled occupancy and convex payload

With zero initialization and $0\le w_i\le1$,

$$P_t=\sum_{i=1}^t\alpha_{i:t}v_i,\quad C_t=\sum_{i=1}^t\alpha_{i:t}=1-\beta_t,\quad 0\le C_t\le1.$$

If $\|v_i\|\le V$, then $\|P_t\|\le VC_t\le V$. When $C_t>0$, $P_t/C_t$ lies in the convex hull of the written values.

**Proof.** Unroll the recurrence by induction. The weight sum satisfies the same recurrence as $C$. Alternatively, $1-C_t=a_t(1-C_{t-1})$, giving the product formula. Coefficients are nonnegative; the triangle inequality proves the norm bound and normalization makes their sum one. This is a weighted average, not a latest-value guarantee.

### B2. Exact payload isolation, overwrite and commuting writes

A write with $w_j=0$ leaves $P_j,C_j$ unchanged. A full write $w_j=1$ sets $P_j=v$, $C_j=1$, $Z_{j,f}=1$, $J_{j,f}=Wv$. Payload overwrites to distinct addresses commute; two overwrites to the same address leave the later value.

**Proof.** Substitute zero or one. A distinct-address update changes a different coordinate function, so evaluating either order at any address gives the same result. At one address the second replacement discards the first. The direct-store laws are checked in Lean. This commutativity does **not** extend to all temporal state: rotating between writes can encode their order. Exact isolation presumes the selected address is correct and no subsequent mixer modifies stored payloads across slots.

### B3. Conditional exact latest-value memory and relational execution

Suppose each active identity has a distinct stable address, corrections perform full overwrite at that address, other writes use other addresses, and a query gathers the corresponding payload. Then every query returns the latest committed value for that identity. A fixed $H$-step pointer executor returns the result of the stored $H$-fold transition under the same correctness assumptions.

**Proof.** Induct over commits. A target commit replaces its value by B2 and non-target commits preserve it. For pointer execution, the base read returns the stored first transition; each correct subsequent gather extends the chain by one. The theorem is conditional on representation and routing. It does not supply gold identities, programs or routes to a benchmark, establish semantic understanding, or promise unbounded traversal with constant computation.

### B4. Soft write leakage

For finite slot logits and a strictly positive sigmoid admission, every softmax slot weight is positive in exact arithmetic. Two initial payloads subjected to the same subsequent slot write coefficients and payload sequence differ by

$$\Delta P_t=\left(\prod_{i=1}^t(1-w_i)\right)\Delta P_0.$$

For $\sum_i w_i\to\infty$, their initial distinction tends to zero. If $w_i\ge\delta>0$, its magnitude is at most $(1-\delta)^t\|\Delta P_0\|$.

**Proof.** Exponentials and the sigmoid are positive. Subtract the two recurrences and induct. Since $1-w\le e^{-w}$ on $[0,1]$, the product is at most $e^{-\sum w_i}$. For baseline normalized logits in $[-6,6]$, each softmax share is at least $[1+(S-1)e^{12}]^{-1}$; a uniform admission lower bound is additionally required for a uniform write lower bound. Float underflow can create zeros but is not a robust isolation mechanism. Top-k sparsity gives exact unselected zero weights in the ideal forward rule; computing a dense score array still costs dense work.

### B5. Normalization benefit and its limit

In the audited one-slot-plus-null control with no phase score, unit payload and $P=C=w>0$, the unnormalized read is $w^2/(1+w)$ and the conditional-mean read is $w/(1+w)$, provided no epsilon clamp is active.

**Proof.** Slot logit $\log C$ and null logit zero give probability $C/(1+C)$. Multiply by $P$ or $P/C$. This is an algebraic attenuation comparison, not a quality ordering. If $C,\widehat C\ge c>0$ and $\|P\|\le M$,

$$\left\|\frac{\widehat P}{\widehat C}-\frac{P}{C}\right\|\le\frac{\|\widehat P-P\|}{c}+\frac{M|\widehat C-C|}{c^2}.$$

Add and subtract $P/\widehat C$ to prove the bound. Small occupancy can amplify errors. A direct gather removes the competing-slot/null softmax factor but retains the weighted-mixture limitation in $P$.

### B6. Robust routing margins and coordinate invariance

A tree decision $\operatorname{sign}(n^Th+c)$ is unchanged by perturbation $\delta h$ whenever $|n^Th+c|>\|n\|\|\delta h\|$. If this holds along the original path, the entire route is unchanged. For orthogonal $Q$, $(Qx)^T(Qy)=x^Ty$ and $\|Qx-Qy\|=\|x-y\|$.

**Proof.** Cauchy-Schwarz bounds the change in the decision scalar; induction preserves the visited path. Orthogonality gives $Q^TQ=I$ and the two geometric identities. Geometry provides coordinate-consistent structure, but a common rotation alone cannot improve all pairwise similarities: those similarities are invariant. Learning useful addresses is a separate problem.

## C. Time, binding and expressive distinctions

### C1. Unrolled joint moment and bounds

For zero initial state,

$$J_{t,f}=\sum_{i=1}^t\alpha_{i:t}\exp\left(i\sum_{u=i+1}^t\theta_{u,f}\right)Wv_i.$$

If $\|Wv_i\|\le U$, then $\|J_{t,f}\|\le UC_t$ and $|Z_{t,f}|\le C_t$. At a no-write step, rotation preserves each temporal vector's norm.

**Proof.** Unroll by induction; products of phases add their angles. Every phase has unit magnitude. Apply the triangle inequality and B1. Multiplying by a unit complex number preserves the Euclidean norm; injections and forgetting generally do not.

### C2. Separate content and time can lose their association

Use the same writes $w_1=1/2,w_2=1/4$ and phase schedule in two histories:

| History | Earlier payload | Latest payload |
|---|---|---|
| A | $(1/2,0)$ | $(0,3/4)$ |
| B | $(0,1/2)$ | $(3/4,0)$ |

Both yield $P_2=(3/16,3/16)$, $C_2=5/8$, and $Z_{2,f}=(3/8)e^{i\theta_{2,f}}+1/4$. Their latest payloads differ. No deterministic decoder receiving only this tuple and the same query can be correct on both.

**Proof.** The surviving earlier coefficient is $(1-1/4)(1/2)=3/8$, the new coefficient $1/4$. Substitution gives the common tuple. A function maps equal inputs to equal outputs, whereas the required outputs differ. The claim concerns this aggregate tuple, not an entire network with other slots and local state.

### C3. Exact condition for the proposed binding to distinguish that collision

For the same histories,

$$J^A_{2,f}-J^B_{2,f}=\frac{3}{16}(e^{i\theta_{2,f}}-1)W(1,-1).$$

The full joint state separates them exactly iff at least one retained frequency has nonunit phase and $W(1,-1)\ne0$. A downstream read must also preserve that difference.

**Proof.** Subtract the two unrolled sums in C1. The earlier payload difference is $(1/2)(1,-1)$; the latest difference is $-(3/4)(1,-1)$. Multiplying by their surviving weights gives the displayed factorization. A scalar times a vector over $\mathbb C$ vanishes iff one factor vanishes. A linear read $R$ detects the contrast iff $R(J^A-J^B)\ne0$; a real-valued read must test its actual real/sine projection, not assume a complex contrast is visible. This proves additional information can exist, not learned latest-value recovery for arbitrary histories.

### C4. Restricted finite-event reconstruction

Choose harmonic frequencies $\theta_{t,f}=f\omega$ for $f=0,\ldots,F-1$, including the zero moment, and suppose exactly $N\le F$ surviving events have known distinct nodes $z_i=e^{i\omega(t-i)}$ and known nonzero weights $\alpha_i$. Then all projected values $Wv_i$ are uniquely identifiable from $J_{t,f}$ in exact arithmetic.

**Proof.** C1 is $J_f=\sum_i z_i^f x_i$ with $x_i=\alpha_i Wv_i$. The first $N$ rows form a Vandermonde matrix with determinant $\prod_{i<j}(z_j-z_i)\ne0$. Invert it for each payload coordinate and divide by $\alpha_i$. The zero-frequency moment can instead be $WP_t$ when updates match exactly. This is sufficient for complex amplitudes and is not a necessary minimum for real-valued special cases. The baseline's logarithmically spaced frequencies are not this specified harmonic family. Unknown event times, vanished weights, low-rank projection, aliasing, ill-conditioning and learning the inverse remain limitations. Recovering $v_i$ itself additionally requires $W$ injective on the allowed value set.

### C5. Compressed projection has a nullspace

If $W:\mathbb R^{d_v}\to\mathbb R^r$ has $r<d_v$, there is a nonzero $u$ with $Wu=0$. Joint moments cannot distinguish two otherwise identical streams differing only by an event displacement $u$ when the observed information is only those projected moments.

**Proof.** Rank-nullity gives nullity at least $d_v-r>0$. C1 is linear in $Wv$, so that displacement changes no moment. The unprojected $P$ or another network pathway may still distinguish the streams; the claim is deliberately about the compressed joint path.

### C6. Relative phase, aliases and near-aliases

A no-write fixed-frequency channel satisfies $J_{t+a,f}=e^{ia\omega_f}J_{t,f}$. Thus differences in age act by relative rotation. If all $\omega_f$ are integer multiples of $2\pi/P$, ages differing by integer $P$ have identical phases. Even without exact common periodicity, fixed $F$ phases admit arbitrarily close age codes.

**Proof.** Repeated multiplication proves the first two claims. Partition each phase circle into $M$ arcs. Among ages $0,\ldots,M^F$, two lie in the same one of $M^F$ product cells. Their $F$ complex phase coordinates differ in Euclidean norm by at most $2\pi\sqrt F/M$. Increasing $M$ makes the code separation arbitrarily small. This excludes a uniform robust separation of all unbounded ages. With input-dependent angles, accumulated phase records a path-dependent signal, not elapsed token distance unless that relationship is explicitly constrained. Finite precision further bounds the number of distinct represented states.

### C7. Noncommuting geometric operators distinguish some orders

Let $R_x$ and $R_z$ be quarter-turn rotations about the x and z axes. For $e_y=(0,1,0)$, $R_zR_xe_y=e_z$ while $R_xR_ze_y=-e_x$. Both products preserve norms, and their multiplication remains associative.

**Proof.** Apply the rotations in the stated order to coordinate basis vectors. Orthogonal products are orthogonal because $(AB)^T(AB)=B^TA^TAB=I$. Associativity is matrix multiplication. Distinguishable states can be destroyed by a subsequent invariant or low-rank read. Two-dimensional rotations commute, but even scalar affine updates need not: $s\mapsto as+u$ and $s\mapsto bs+v$ differ by $(b-1)u+(1-a)v$ between the two orders. Noncommutativity is an expressivity tool, not a proof of semantic reasoning.

### C8. Phase ablation is not path removal

With zero initialization and all $\theta_{t,f}=0$, $Z_{t,f}=C_t$ and $J_{t,f}=WP_t$. Thus disabling rotation retains occupancy and projected-content features. Conversely, if all reads of a phase state and all downstream uses of its generating parameters are removed, the output is independent of those parameters and its derivative with respect to them is zero wherever the derivative exists.

**Proof.** At zero rotation the recurrences for $Z$ and $C$ are identical. Linearity of $W$ gives the same recurrence and initialization for $J$ and $WP$. Induction gives equality. A variable with no directed path to the output cannot change that output in a deterministic computational graph. This is a statement about graph dependence, not a count of inactive parameters for every model variant. Carrying unused state may still cost memory and time.


## D. Stability, channel computation and hard limits

### D1. Stability of contractive geometric recurrence

If $\|A_t\|_2\le\rho_t\le1$ and $\|b_t\|\le B_t$, then

$$\|s_t\|\le\left(\prod_{i=1}^t\rho_i\right)\|s_0\|+\sum_{j=1}^t\left(\prod_{i=j+1}^t\rho_i\right)B_j.$$

For $\rho_t\le\rho<1$, $B_t\le B$, this is at most $\rho^t\|s_0\|+B(1-\rho^t)/(1-\rho)$. Without strict contraction, bounded injections alone permit linear growth.

**Proof.** Use submultiplicativity and the triangle inequality on one step and induct. Summing a geometric series proves the second statement. The counterexample $A=I,b\ne0$ gives $s_t=s_0+tb$. For $A=\rho Q$ with orthogonal $Q$, $\|A\|_2=\rho$. For $A=DR$ with orthogonal $R$, $\|A\|_2=\|D\|_2$. A1 remains valid for dense matrices even if their compact proposed representation is not closed.

### D2. Numerical and initial-state perturbations

If the computed recurrence satisfies $\widehat s_t=A_t\widehat s_{t-1}+b_t+\epsilon_t$, then its error obeys D1 with initial error and injections $\epsilon_t$. If coefficients are also perturbed, the injection additionally contains $(\widehat A_t-A_t)\widehat s_{t-1}+(\widehat b_t-b_t)$ when comparing against $A_t$.

**Proof.** Subtract recurrences and apply D1. This bounds error **given** local residual bounds; it does not establish those bounds for an arbitrary kernel, dtype, nonlinear gate or reduction tree. Floating arithmetic, underflow, serialization, overflow and gradient behavior need implementation evidence.

### D3. Gradient transport under fixed coefficients

Holding the coefficient sequence fixed, $\partial s_t/\partial s_j=A_t\cdots A_{j+1}$ and its norm is at most $\prod_{i=j+1}^t\rho_i$. Pure orthogonal transport preserves gradient norm along this state path. Strict retention contraction can cause vanishing gradients.

**Proof.** Apply the chain rule to the affine recurrence. Input- or state-dependent coefficient generation adds derivative terms to total network gradients. Readouts, residuals, channel mixers and training loss can amplify or suppress gradients. This theorem is not an optimization-convergence or global no-explosion claim.

### D4. Walsh orthogonality and the structured mixer

Define $H_1=[1]$ and $H_{2n}=2^{-1/2}\begin{bmatrix}H_n&H_n\\H_n&-H_n\end{bmatrix}$. Then $H_d^TH_d=I$. A butterfly computes $H_dx$ with $O(d\log d)$ arithmetic. For $M=H_d^TBH_d$, $\|M\|_2=\|B\|_2$, and $\operatorname{rank}(M)=\operatorname{rank}(B)$.

**Proof.** Block multiplication cancels cross terms and gives identity by induction. Each doubling has $d$ additions/subtractions and there are $\log_2d$ stages. Orthogonal changes of basis preserve singular values and rank. A band matrix has at most $d(2p+1)$ entries and costs $O(dp)$ to apply. Conjugation is an invertible linear map on matrices, so a strict band subspace remains a strict subspace of dimension below $d^2$. Orthogonal preprocessing cannot make that single structured layer express every dense map. Pointwise nonlinearities and stacks may add expressivity; equality of trained quality does not follow.

### D5. Closed blocks versus diagonal-times-rotation compression

Fixed block-diagonal matrices are closed under multiplication. Scalar-retained orthogonal blocks are also closed. General $D R$ with diagonal $D$ and orthogonal $R$ need not be closed as a single pair of that form.

**Proof.** Blocks multiply independently. $(\rho_2Q_2)(\rho_1Q_1)=\rho_2\rho_1Q_2Q_1$. Every matrix $DR$ has orthogonal rows because $(DR)(DR)^T=D^2$ is diagonal. Choose $D_1=\operatorname{diag}(2,1)$ and a $45$-degree rotation $R_2$. The rows of $R_2D_1$ have nonzero inner product (magnitude $3/2$), so this product of two legal $DR$ factors has no single $DR$ form. Full fixed-size blocks restore closure with the composition cost counted in the specification.

### D6. Finite-state information lower bound

A memory of at most $B$ bits that must exactly answer every coordinate query about $N$ independent symbols from an alphabet of size $K$ requires $B\ge N\log_2K$.

**Proof.** There are $K^N$ symbol sequences and at most $2^B$ memory states. If $2^B<K^N$, two different sequences share a state. They differ at some coordinate; the same coordinate query requires different answers from identical state, a contradiction. Hence $2^B\ge K^N$. Quantized continuous states obey this counting argument. Unlimited exact-precision real numbers do not satisfy the finite-bit premise. Approximate average-case retrieval requires a different stated error/distribution model. Fixed finite state therefore cannot universally reproduce lossless growing-history storage over arbitrarily long inputs.

### D7. Why quality and speed targets are not theorems here

The previous results do not imply 95% Transformer quality, 5x measured throughput, 75% total-memory savings, 99% task execution, learned semantic binding or novelty.

**Reason.** The premises constrain transition algebra, representation and storage, not the optimizer's resulting weights, data distribution, task interpreter, kernel implementation or baseline tuning. Setting $W=0$ still satisfies many invariants while destroying the compressed joint binding information; the separate payload path may remain useful. A slow interpreter still implements an $O(T)$ recurrence. Thus these claimed consequences admit counterexamples even when the algebraic premises hold. They must be evaluated on real data and actual hardware with matched training protocols.

### D8. Residual and normalization stability require additional bounds

If a channel function $f$ is $K$-Lipschitz, its residual map $x\mapsto x+f(x)$ is at most $(1+K)$-Lipschitz. A stack has the product of layer bounds, so stable recurrent transport does not guarantee a globally contractive network. For layer normalization $N(x)=\gamma\odot[(x-\bar x)/\sqrt{\operatorname{var}(x)+\epsilon}]+\beta$ with $\epsilon>0$, its Euclidean Lipschitz bound is at most $\|\gamma\|_\infty/\sqrt\epsilon$.

**Proof.** The residual bound follows from the triangle inequality; composition multiplies Lipschitz bounds. For normalization let $P=I-\mathbf1\mathbf1^T/d$, $u=Px$, and $a=\|u\|^2/d+\epsilon$. The Jacobian before affine scaling is $a^{-1/2}P-a^{-3/2}uu^T/d$. On the centered subspace its eigenvalues are $a^{-1/2}$ in directions perpendicular to $u$ and $\epsilon a^{-3/2}$ along $u$, both at most $\epsilon^{-1/2}$; on the constant subspace it is zero. Multiplication by diagonal $\gamma$ supplies the factor. Without positive epsilon or bounded gain there is no uniform version of this bound. A nonlinear gated product additionally needs bounds on its factors.
