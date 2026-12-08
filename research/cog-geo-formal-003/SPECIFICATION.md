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
