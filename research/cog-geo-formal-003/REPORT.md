# COG geometric architecture: specification, proofs and limits

7 December 2026

The proof package defines a bounded-memory architecture with direct indexed reads, replacing both token-history self-attention and softmax slot retrieval in the proposed core. It preserves the distinction between payload, age metadata and joint content-time information.

The useful result is a set of precise contracts: what must be true for efficient scans, stable geometric transport, isolated corrections and finite-event reconstruction. These are conditional mathematical guarantees, not an assertion that training already learns the required routes or reaches Transformer quality.

| Deliverable | Scope |
|---|---|
| Mathematical specification | State, routing, transition, dependencies and costs |
| 28 numbered results and limits | Algebra, stability, binding, geometry, complexity and impossibility |
| 24 Lean theorem declarations | Checked subset, including helpers and finite examples |
| Exact and numerical checks | Executable algebra; no learned-model scores |

The decisive constraints are: coefficients must be available before a scan; compact summaries must remain closed under composition; hard writes preserve payload only at correctly separated addresses; and a fixed finite-state memory has finite information capacity. Noncommuting rotations and joint moments expand representational possibilities without removing these constraints.

The complete source package contains the proof terms and verification receipts. This report gives the definitions, paper proofs and exact boundary of machine checking.



# COG GEO FORMAL 003

## Mathematical specification for an efficient architecture without attention

Date: 7 December 2026. Status: proposed architecture with conditional mathematical guarantees. No training or architecture promotion is part of this package.

The construction combines direct addressing, selectively revised payloads, joint content-time moments, compact rotational computation and structured channel mixing. It replaces the **memory reader** as well as token-history self-attention. The existing TRANSPORT-001 and BIND-002 models remain distinct baselines: their softmax-weighted slot reads are attention-style operations.

The word "without attention" has an operational definition here: no query-to-stored-key score array, no normalization of scores over stored slots, and no query-weighted sum over stored values. A direct indexed gather selects one record. It can be represented algebraically by a one-hot vector, and some terminology calls any discrete selection "hard attention". This document claims the specified operations, not a universal definition of that word.

### Source boundary

The inspected baseline is repository `FPC-effortless/cdl-attention-experiment`, commit `934744655c3eac354ea89788773774e0cdba5fda`, paths `research/cog-geo-transport-001/model.py` and `binding.py`. The source has a three-position local mixer (current plus two earlier inputs), input-derived write gates, complex phase channels, and dense slot reads. The new direct-address architecture below is a specification, not a claim that this older source already implements it. The supplied user history motivates the proof obligations; its reported benchmark numbers have not been rerun here.

## 1. Variables and legal dependencies

Fix layer count $L$, width $d$, local window $k$, slot count $S$, value dimension $d_v$, number of phase frequencies $F$, binding rank $r$, rotational state width $q$, block size $b$, and maximum read hops $H$. These are architecture constants independent of sequence length $T$. Let $W:\mathbb R^{d_v}\to\mathbb R^r$ be a learned linear payload projection; $W$ is fixed during inference. It is not an oracle decoder.

At layer $\ell$, a causal local function produces $h_t^\ell$ from lower-layer outputs at positions $t-k+1,\ldots,t$. Missing initial positions use fixed zeros. Channel normalization operates within one position. The scan-compatible version computes write route, write strength, value, rotation and any null decision from $h_t^\ell$ and fixed weights. It cannot use that same layer's carried state to compute those coefficients. Lower-layer outputs can depend on their own history: layers are evaluated in order.

A balanced binary decision tree with static learned node parameters returns a discrete address $a(h)\in\{1,\ldots,S\}$. Each visited node tests $n^Th+c\ge0$. Unused padded leaves route to null. A separate local Boolean commit decision $c_t\in\{0,1\}$ and strength $\eta_t\in[0,1]$ give

$$w_{t,j}=c_t\eta_t\mathbf 1[j=a(h_t)].$$

The read address $b(h_t)$ is computed by another tree. A local null decision or empty occupancy returns a specified zero feature. Otherwise the read is a **gather** of $P_{t-1,b}, C_{t-1,b}, Z_{t-1,b}, J_{t-1,b}$. The output is a fixed-width channel function of the input and that gathered record. There is no score competition between slots. Hard decisions are not usefully differentiable almost everywhere; a surrogate, estimator, search or other learning method remains an empirical design choice. No correctness of learned routes is presumed.

## 2. Memory transition

For each slot $j$, initialize $P_{0,j}=0$, $C_{0,j}=0$, $Z_{0,j,f}=0$, $J_{0,j,f}=0$. Define

$$P_{t,j}=(1-w_{t,j})P_{t-1,j}+w_{t,j}v_t,$$
$$C_{t,j}=(1-w_{t,j})C_{t-1,j}+w_{t,j},$$
$$Z_{t,j,f}=(1-w_{t,j})e^{i\theta_{t,f}}Z_{t-1,j,f}+w_{t,j},$$
$$J_{t,j,f}=(1-w_{t,j})e^{i\theta_{t,f}}J_{t-1,j,f}+w_{t,j}Wv_t.$$

$P$ stores content; $C$ tracks surviving write mass; $Z$ tracks phase mass; $J$ stores **joint** content-phase moments. $Z$ is optional when its utility is not established. At $w=0$, content and occupancy do not change but temporal channels still rotate. Exact isolation is therefore an assertion about **payload and occupancy**, not every state coordinate.

Read-before-write means the current read uses state $t-1$. Current input still reaches the output through the local path. It does not mean question tokens are recognized or prohibited from writing: that requires an accurate commit controller or an externally specified read-only operation mode. An explicit mode is a system interface, not evidence of language understanding.

A normalized feature may use $P/C$ for $C>0$, with zero for $C=0$. An implemented epsilon clamp changes this function when $0<C<\epsilon$; proofs must distinguish the two. The same issue applies to normalized $J$.

## 3. Optional geometric computation state

Use a separate vector $U_t$ partitioned into fixed blocks of size $b$. Its coefficients $\rho,Q,u$ obey the same input-only dependency restriction as the memory coefficients for the scan guarantee. Within block $m$,

$$U_{t,m}=\rho_{t,m}Q_{t,m}U_{t-1,m}+u_{t,m},\qquad 0\le\rho_{t,m}\le1,\quad Q_{t,m}^TQ_{t,m}=I.$$

For $b\ge3$, rotations about different axes can be noncommuting. Products remain in the same fixed block structure. Scalar retention within a block preserves the compact representation $\rho Q$. Arbitrary per-coordinate diagonal retention combined with rotations is generally **not** closed as one diagonal-times-orthogonal pair; retain a full $b\times b$ block when needed and account for its cost.

Independent complex phase channels are two-dimensional planar rotations and commute in their linear parts. Their affine updates can still be order-sensitive because injections occur between rotations. Noncommutativity is sufficient for some additional order distinctions, not necessary for all sequence order sensitivity, nor sufficient for reasoning quality.

## 4. Channel computation and communication

A controlled structured alternative is $M(x)=H_d^TBH_dx$, where $H_d$ is the normalized Walsh-Hadamard transform, $d$ is a power of two, and $B$ is banded with half-bandwidth $p$. Pointwise activation and residual addition can follow. A two-branch gate uses two such transforms and an elementwise product. This family is cheaper than a general dense map when $p\ll d$, but is a strict parameterized subfamily, not a proven capacity-equivalent replacement.

Keep within-time interlayer communication feedforward in layer order. A delayed upper-to-lower bus is causal but can introduce a dependency chain through time that destroys layerwise parallel scans. It is excluded from the base scan guarantee. A bus that is itself a closed linear/affine block can be included in an enlarged scan state; its summary size and composition cost must then be counted.

A task or language interface reads the final computational features. The core does not require a language projection as its cognitive readout. A language-training experiment may attach a vocabulary head, but that head's cost, gradients and quality must be reported separately. Output vocabulary probabilities do not constitute memory attention, although they add work.

## 5. Relational execution contract

A bounded $H$-hop executor can gather a record, interpret its next-address field, and repeat. Each hop reads a single record; all hops at time $t$ use a consistent snapshot unless the operation specification explicitly allows updates. For scan compatibility, hop results can influence the output or the next layer, but not retroactively determine the same layer's already-scanned write coefficients.

If record fields and routes are correct, an induction proves exact execution of the specified transition sequence. This says nothing about whether natural language generated the correct record or program. Semantic interpretation, address generalization, factuality and task success remain separate obligations.

## 6. Carried-state and arithmetic accounting

Counting complex coordinates as two real scalars, the per-session carried state is

$$D=L\left[(k-1)d+S(d_v+1+2F+2Fr)+q\right].$$

For uniform real-scalar byte width $s$, recurrent bytes are $sD$. A pointer field, validity bit, adaptive bus, explicit clock or optimizer buffer must be added if implemented. Weights, workspace, logits and training activations are excluded from this carried-state formula. Inference must discard autograd history; evaluation mode alone is insufficient. Fixed scalar count also does not imply bounded bit storage if arbitrary-precision integers or reals are used.

For the original state dimensions $L=2,k=3,d=128,S=32,d_v=32,F=4,q=0$ and FP32 real components, $r=0$ gives 12,544 bytes (12.25 KiB); $r=4$ gives 20,736 bytes (20.25 KiB); $r=8$ gives 28,928 bytes (28.25 KiB). Each rank increment adds $L S (2F)4=2,048$ bytes. These are formula checks for carried tensors, not newly measured quality-matched deployment memory.

A tree traversal costs $O(d\log S)$ arithmetic per route when only visited nodes execute. A dense classifier followed by argmax costs $O(Sd)$, even if it returns one index. Tree parameters cost $O(Sd)$ per unshared route tree, despite logarithmic per-query evaluation. A direct gather costs $O(d_v+F+Fr)$; $H$ adaptive hops multiply that cost and routing cost by $H$.

Let $D_m=S(d_v+1+2F+2Fr)$. The dense-state recurrence and diagonal scan cost $O(D_m)$ per combine and $O(TD_m)$ per layer over a sequence. Sparse writing alone does not remove the $O(SF(1+r))$ work of rotating all temporal channels in this eager representation. Lazy/global-frame formulations are possible but are separate implementations with precision and indexing obligations.

Compact $b\times b$ blocks require $O(qb)$ state-transition arithmetic and, under ordinary matrix multiplication, $O(qb^2)$ summary composition arithmetic. For fixed $b$, both are linear in $q$. The channel mixer costs $O(d\log d+dp)$ and has at most $d(2p+1)$ learned band coefficients per branch. Projections, local mixing, routing, activations and an optional vocabulary head add their own dimension-dependent terms.

For fixed architecture dimensions and bounded $H$, total sequence arithmetic is $O(T)$; recurrent decode work and carried state are $O(1)$ **with respect to history length**. These statements do not mean zero storage or one arithmetic operation. Work-efficient prefix scans have $O(\log T)$ combine stages when coefficients are available in advance. A $K$-token chunk implementation that processes chunks sequentially has approximately $O(\lceil T/K\rceil\log K)$ stages, not global logarithmic depth. Stacked layers multiply span by $L$ plus coefficient generation and read computation.

## 7. Claims that require evidence beyond these proofs

The following are targets, not consequences of the algebra: at least 95% of matched Transformer quality, 5x inference throughput, 75% total deployed-memory reduction, 99% end-to-end verified task execution, learned correct addressing, semantic role generalization, optimization convergence, lower energy, competitive GPU training and novelty. Define the quality metric and direction before interpreting percentages of loss. Compare actual equal exposure, equal measured compute and equal wall time learning curves; count active parameters and total state separately.

The mathematical evidence supports a constrained candidate worth evaluating. It cannot prove a trained replacement for all Transformer behavior from bounded memory, rotations or scan associativity alone.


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


# Verification report

Completed 7 December 2026. Source baseline: `934744655c3eac354ea89788773774e0cdba5fda`. No optimizer steps, language evaluations or GPU benchmarks were performed.

## Scope and evidence

| Evidence | Result | What it establishes |
|---|---|---|
| Lean 4.19.0 compilation | Passed | 24 theorem declarations, including helper and concrete-example results |
| Proof-source audit | Passed | No project axiom declarations, sorry, admit, unsafe or native_decide tokens outside comments; every theorem has an axiom report |
| Exact symbolic checks | 6 groups passed | Specified SymPy identities and exact finite examples |
| Numerical recurrence | 87 prefix states checked | Serial and ordered tree results agree at the tested inputs and tolerance |
| Chunked recurrence | 36 length/chunk combinations passed | Tested restart equivalence, including empty, singleton and odd lengths |
| Direct address and memory checks | Passed | Fixture route execution, one-record gather, empty read, payload isolation, global temporal rotation, overwrite and normalization |
| Binding controls | Passed | The stated A/B marginals collide, joint difference matches the formula, and zero-phase/projection-kernel controls lose information |
| Fixed block rotations | Passed | Tested noncommuting order, orthogonality, norm preservation and ordered associativity |

The numerical checks use float64/complex128 with explicit tolerance. They are algebra fixtures with precomputed coefficients and addresses, **not learned retrieval accuracy**. The exact symbolic checks establish their particular expressions; they are not Lean certificates. Logs and JSON receipts are under `evidence/`.

## What Lean actually checks

The affine theorem is parameterized by explicit coefficient monoid, offset monoid and distributive-action laws. A concrete natural-number instance is supplied. No real/complex instantiation, floating-point implementation refinement or complexity proof is included. The ordered binary-tree theorem proves equivalence to a flattened ordered fold for any supplied tree shape; it does not prove that the NumPy code constructs that tree correctly or that its runtime is parallel.

Direct-store results prove same-address readback, non-target preservation, last-write replacement, distinct-write commutation and preservation across any list of writes avoiding a query. These are generic store properties, not correctness of a learned router.

The collision certificate uses exact integer numerators with denominator 64 for the particular example: payload numerator $(12,12)$ and occupancy numerator 40. Every selected multiplication is exactly representable. The fixed-grid definitions use integer division for general inputs, so they are not a general rational-number implementation. Equality and different latest values imply the checked decoder impossibility for the represented payload/occupancy tuple; the temporal marginal's equality is established separately in the paper proof and exact symbolic check.

The capacity certificate is only the finite 3-histories-to-2-states case. The general $B\ge N\log_2K$ lower bound is a paper proof. Stability, routing margins, Vandermonde identifiability, Walsh complexity, Lipschitz bounds and finite-precision error bounds are also paper proofs, not fully formalized Lean results.

Lean's axiom reports list only standard foundations `propext` and `Quot.sound` where used; several theorems use none. No `sorryAx` appears. The file is trusted through Lean's kernel and its stated algebraic hypotheses, not because a text scan found no forbidden token.

## Review corrections incorporated

- Replaced the existing softmax slot reader in the proposal with a precisely defined indexed gather.
- Restricted scan coefficients to quantities available before the corresponding scan; nonlinear memory-aware gates do not inherit the same guarantee automatically.
- Distinguished payload isolation from continued rotation of temporal channels.
- Corrected the reference to use separate frequency and projection-rank dimensions and to rotate temporal state at all slots.
- Used an O(T)-combine ordered scan rather than a recursive O(T log T) verifier.
- Required identical future write coefficients in the soft-leakage difference theorem.
- Restricted finite-event reconstruction to stated phase-node and rank conditions.
- Distinguished paper proofs, generic Lean algebra, exact finite certificates and floating numerical checks.

## Remaining work

Formalize real/complex instances, analytical bounds and generalized finite-capacity arguments in a mathematics library; establish a refinement relation between the model implementation and specification; design and train a genuinely learned discrete router; then evaluate real-language binding and quality under calibrated exposure/compute/time budgets. GPU throughput, end-to-end memory and successful-session cost remain empirical measurements. The theoretical state formula alone cannot certify the user's deployment targets.

The separate joint research index could not be read with the active Pages connection. `INDEX_ENTRY.md` preserves the ready-to-append entry; this package makes no claim that the index itself changed.


# Sources and provenance

## Inspected implementation

- [Pinned TRANSPORT source](https://github.com/FPC-effortless/cdl-attention-experiment/blob/934744655c3eac354ea89788773774e0cdba5fda/research/cog-geo-transport-001/model.py)
- [Pinned BIND source](https://github.com/FPC-effortless/cdl-attention-experiment/blob/934744655c3eac354ea89788773774e0cdba5fda/research/cog-geo-transport-001/binding.py)

Both were read through the GitHub connector and the branch was cloned at that commit. This package preserves the baselines; new mathematical and executable specifications live in a separate directory. It does not re-certify past GPU campaigns or claim the joint index was updated.

## Primary literature checked

- [Gated Slot Attention, arXiv 2409.07146v2](https://arxiv.org/abs/2409.07146v2). The primary abstract describes bounded recurrent slots with softmax-linked computation. It is relevant prior art and a comparator, not evidence for the direct-index candidate's quality.
- [Gated Delta Networks, arXiv 2412.06464v3](https://arxiv.org/abs/2412.06464v3). The primary abstract distinguishes adaptive forgetting from targeted delta updates and describes a parallel training algorithm. A slotwise convex overwrite is not the same update.
- [Retentive Network, arXiv 2307.08621v4](https://arxiv.org/abs/2307.08621v4). The primary abstract reports parallel, recurrent and chunkwise execution. Recurrence/parallel equivalence is therefore not claimed as novel here.
- Semidirect Fourier Delta Attention, arXiv 2607.11897, was named in the supplied history. Its primary page could not be retrieved in this session; secondary indexed text was not used as proof or as a basis for novelty conclusions.

All mathematical arguments in THEOREMS.md are stated directly with their assumptions. Standard affine composition, Vandermonde invertibility, orthogonal norm preservation and pigeonhole arguments are used as established mathematics, not claimed inventions.

## Evidence classes

1. Paper proofs: THEOREMS.md gives the exact propositions and arguments.
2. Lean proof checking: formal/Core.lean and evidence/lean-check.log cover only the named algebraic, store and finite example results. Explicit algebraic structure hypotheses are not hidden empirical assumptions. Standard Lean foundational axioms are listed in the log.
3. Exact symbolic checks: reference/check_exact.py verifies specified polynomial identities and finite examples with SymPy.
4. Floating numerical checks: reference/check_reference.py compares executable specifications at finite test inputs; it does not replace universal proof.
5. Learned quality and hardware efficiency: not measured in this package.

Three gpt-6-luna subagents produced scan, binding and architecture reviews; the coordinating agent checked and integrated their work, requested corrections, and owns the final claims. Model choice follows the request to use lower-cost subagents. No billing-cost measurement is asserted.
