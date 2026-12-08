# Binding and impossibility results for the COG geometry candidate

This note isolates what follows mathematically from the proposed update rules. The results are statements about the specified recurrence and ideal arithmetic; they do not establish that a trained model implements the recurrence or learns to retrieve from it.

## 1. Setup and notation

Let a write have weight `w ∈ [0,1]`, position/value vector `v ∈ R^d`, and orientation `θ`. The candidate marginal updates are

\[
 P'=(1-w)P+w v,\qquad C'=(1-w)C+w,\qquad Z'=(1-w)e^{i\theta}Z+w.
\]

For feature `f`, the proposed joint channel is

\[
 J_f'=(1-w)e^{i\theta_f}J_f+wLv,
\]

where `L : R^d → C^q` is a fixed linear map (the scalar-complex case is `q=1`). Unless stated otherwise, states start at zero. Products and equalities below are exact. A later section gives perturbation bounds.

The recurrence below starts from zero. For two writes with weights `w₁=1/2`, `w₂=1/4` and the same orientation schedule, compare histories

\[
 A: v_1=(1/2,0),\;v_2=(0,3/4),
 \qquad
 B: v_1=(0,1/2),\;v_2=(3/4,0).
\]

These are the same two axis values assigned in opposite order. The position marginal after two writes is

\[
 P_2=(1-w_2)w_1v_1+w_2v_2=\tfrac38v_1+\tfrac14v_2.
\]

For both histories, `P₂=(3/16,3/16)`. The occupancy marginal is also identical:

\[
 C_2=1-(1-w_1)(1-w_2)=5/8.
\]

The orientation marginal is independent of the values. With zero initial state it is identical in both histories and equals `Z₂=(3/8)e^{iθ₂}+1/4` under the stated update. Thus the separate marginals collide exactly for this pair of histories.

For the joint recurrence, applying the updates gives

\[
 J_{f,2}=\tfrac38 e^{i\theta_{2,f}}Lv_1+\tfrac14Lv_2.
\]

If the same phase `θ₂` applies to the compared channel, then

\[
 J_{A,2}-J_{B,2}=\tfrac{3}{16}(e^{i\theta_2}-1)L(1,-1).
\]

A full joint-vector observation distinguishes these histories if and only if this vector is nonzero: equivalently, `θ₂≠0 (mod 2π)` and `L(1,-1)≠0`. For a projected readout `q*J`, the necessary and sufficient condition is

\[
 (e^{i\theta_2}-1)q^*L(1,-1)\ne0.
\]

So the collision is broken only when the phase and the chosen spatial map/readout preserve this particular axis contrast. At `θ₂=0`, or when `(1,-1)` lies in the kernel of `L` or of the observed projection, these histories still collide in that joint observation.

## 3. Exact discrimination and failure cases

For the two histories in the preceding calculation, a full `J` observation separates them exactly when `(e^{iθ₂}-1)L(1,-1)≠0`. If the system exposes only a projection `q*J`, the exact necessary and sufficient condition is `(e^{iθ₂}-1)q*L(1,-1)≠0`. This is a condition on the given recurrence and histories; it does not assume that feature identity is injected as a phase on the fresh write.

The collision persists in these cases:

1. **Zero phase difference.** If `θ₂=0 (mod 2π)`, both histories produce the same joint state because the order-sensitive contrast is canceled by the retention-weighted sum.
2. **Spatial or readout kernel.** Even when `θ₂` is nonzero, the channel cannot distinguish this pair if `L(1,-1)=0`; a projected readout also fails if `q*L(1,-1)=0`.
3. **Phase aliasing.** Distinct nominal phases that are equal modulo `2π`, or that quantize to the same represented phase, have no phase contrast.
4. **Later writes.** Subsequent shared writes can contract or erase a previously nonzero difference. A common write with no intervening rotation multiplies the difference by `1-w`; `w=1` erases it.

These conditions establish pairwise discriminability for the stated histories, not general feature-binding correctness for arbitrary inputs.

## 4. Event reconstruction from known phase codes

### Theorem 3 (Vandermonde reconstruction for the unrolled recurrence)

Let there be `T` writes, with weights `w_i`, values `v_i`, and a harmonic feature schedule `θ_{t,f}=fω` for integer channel/frequency index `f`. Unrolling

\[
 J_{f,t}=(1-w_t)e^{if\omega}J_{f,t-1}+w_tLv_t,\qquad J_{f,0}=0,
\]

gives

\[
 J_{f,T}=\sum_{i=1}^T \alpha_i z_i^f Lv_i,\qquad
 \alpha_i=w_i\prod_{r=i+1}^T(1-w_r),\qquad
 z_i=e^{i\omega(T-i)}.
\]

If exactly `N` terms have nonzero `α_iLv_i`, and their known phase nodes `z_i` are pairwise distinct, then `N` frequency observations `f=0,…,N-1` uniquely recover the `N` vector amplitudes `x_i=α_iLv_i` in exact arithmetic. Indeed, coordinatewise this is `J=Vx` with `V_{f,i}=z_i^f`; its determinant is `∏_{i<j}(z_j-z_i)≠0`. If `α_i` is known and nonzero and `L` is invertible on the relevant value subspace, the values `v_i` are then recoverable on that subspace. More generally, `F≥N` frequencies suffice by using any `N` of them, and a rank-`N` measurement matrix is the exact condition.

For a general time-varying harmonic schedule `θ_{t,f}=fω_t`, the same unrolling yields nodes

\[
 z_i=\exp\!\left(i\sum_{r=i+1}^T\omega_r\right)
\]

with the same retention coefficients `α_i`. The distinct-node condition applies to these cumulative phases. The `f=0` component is `J_{0,T}=\sum_iα_iLv_i`; it agrees with `LP_T` when `P` follows the matching recurrence from zero. Thus a position projection can supply the zero-frequency moment only under that matching linear map and update.

**Proof.** Repeated substitution of the recurrence shows that write `i` is multiplied by each later retention factor `(1-w_r)` and each later rotation `e^{ifω_r}`. Collecting those factors gives `α_i` and `z_i^f`. The Vandermonde determinant formula gives invertibility for distinct nodes. Recovering `v_i` from `x_i` additionally requires division by the known nonzero `α_i` and inversion of `L` on the value subspace. ∎

This theorem proves identifiability of a finite linear inverse problem under a known schedule. It does **not** imply that a trained model learns the schedule, preserves all frequency observations, separates an unknown number of events, or retrieves an event at a requested time. Distinctness can fail through phase aliasing (for constant `ω`, ages whose difference is a multiple of `2π/ω` share a node). Even distinct nodes do not guarantee numerical stability: close nodes can make the Vandermonde matrix ill-conditioned.

A learned per-token phase also need not represent elapsed time. The effective phase between a write and read is the sum of intervening phase increments; unless these increments are calibrated to elapsed-time deltas, it encodes the path or number of updates, not necessarily wall-clock or event time. Irregular gaps and missing updates therefore require an explicit time-aware schedule or additional assumptions.

## 5. Capacity limits for finite state

### Theorem 4 (pigeonhole lower bound)

A deterministic memory with at most `b` bits has at most `2^b` internal states. If it must store and later recover an arbitrary sequence of `m` facts, each independently chosen from a set of `K` possibilities, with zero error, then

\[
 2^b\ge K^m,\qquad b\ge m\log_2 K.
\]

For an unbounded fact domain, no fixed finite-state memory can support exact lossless storage of arbitrarily many arbitrary facts.

**Proof.** There are `K^m` possible fact sequences. If two different sequences map to the same internal state, choose a position at which they differ. A decoder asked for that position sees the same state and query on both inputs, so must return the same answer, contradicting exact recovery. Thus every sequence needs a distinct state, requiring at least `K^m` states. Taking base-2 logarithms gives the bound. ∎

This is a zero-error bound. Randomized approximate retrieval has different information-theoretic bounds and needs an explicit error model. A continuous vector written in finite precision is also a finite-state memory: once the number of representable configurations is fixed, the same counting argument applies.

## 6. Phase aliasing and finite precision

### Proposition 5 (periodicity and quantization)

A phase code based only on `e^{iθ}` cannot distinguish `θ` from `θ+2πn` for integer `n`. If phase is quantized with bin width `Δ`, phases assigned to the same bin produce identical codes. With a bounded phase error `|δ|≤ε`, the complex code error obeys

\[
 |e^{i(θ+δ)}-e^{iθ}|=2|\sin(δ/2)|\le |δ|.
\]

For `k` repeated rotations with per-step errors `δ_t`, the total phase error is `∑_{t=1}^k δ_t` modulo `2π`; before wraparound its magnitude is at most `∑|δ_t|`, and the chordal code error is at most that sum.

**Proof.** Periodicity is `e^{i2πn}=1`. The chord formula follows from factoring out `e^{iθ}` and using `|e^{iδ}-1|=2|sin(δ/2)|`; `|sin x|≤|x|` gives the inequality. Rotations add their angles, so errors add before reduction modulo `2π`; apply the same chord bound to the accumulated error. ∎

Consequently, exact phase identifiability assumes exact phase arithmetic or a separation margin exceeding quantization and noise. Finite precision also limits the number of distinct phase codes, irrespective of the continuum of ideal angles.

## 7. Soft writes, leakage, and hard isolation

Consider a target channel `T` and a non-target channel `N`. Suppose each write injects a desired signal `s_t` into `T` and leakage `ℓ_t` into `N`, while both channels contract prior state by `α_t=1-w_t`, with `0≤α_t≤1`:

\[
 T_t=α_tT_{t-1}+s_t,\qquad N_t=α_tN_{t-1}+ℓ_t.
\]

Unrolling gives

\[
 N_n=\Bigl(\prod_{r=1}^nα_r\Bigr)N_0+
 \sum_{t=1}^n\Bigl(\prod_{r=t+1}^nα_r\Bigr)ℓ_t.
\]

If `N₀=0` and `||ℓ_t||≤ε_t`, then

\[
 ||N_n||≤\sum_{t=1}^n\Bigl(\prod_{r=t+1}^nα_r\Bigr)ε_t.
\]

In particular, if each leakage is at most `ε` and every `w_t≥w_min>0`, then `α_t≤1-w_min` and

\[
 ||N_n||≤ε\sum_{j=0}^{n-1}(1-w_{min})^j≤ε/w_{min}.
\]

Without a positive lower bound on write weights, the safe bound is `nε`; repeated soft leakage can accumulate. With a desired write magnitude `S_t` and a known leakage ratio `||ℓ_t||≤ρ||s_t||`, the same unrolling gives an explicit bound relative to the write history, but it does not make leakage exactly zero.

### Exact sparse hard overwrite

If a write selects exactly one channel `f` and performs `J_f←u` while all `J_g←J_g` for `g≠f`, then an induction on writes shows that no write to `f` changes any non-target channel. This is exact isolation in the update rule. If a later shared operation mixes channels, or selection has nonzero soft weights on other channels, the induction no longer applies. Hard isolation is a property of the specified sparse write operator, not a consequence of learning alone.

## 8. Convex occupancy normalization and noise

### Proposition 6 (invariant occupancy range)

If `C₀∈[0,1]` and `w_t∈[0,1]`, then the recurrence `C_t=(1-w_t)C_{t-1}+w_t` keeps `C_t∈[0,1]`. For `P_t=(1-w_t)P_{t-1}+w_tv_t`, if every `v_t` lies in a convex set `K` and `P₀∈K`, then every `P_t∈K`. The expanded identity is

\[
 P_t=\Bigl(\prod_{r=1}^t(1-w_r)\Bigr)P_0+\sum_{j=1}^t w_j\Bigl(\prod_{r=j+1}^t(1-w_r)\Bigr)v_j.
\]

Its coefficients are nonnegative and sum to one. For `C₀=0`, the written-value coefficients sum to `C_t=1-\prod_{r=1}^t(1-w_r)`.

**Proof.** Each update is a convex combination of the previous value and `1` (for `C`) or `v_t` (for `P`). The interval and convex set are closed under convex combinations. The expanded expression follows by induction; its coefficients are nonnegative and their sum is one. ∎

When `C_t>0`, `P_t/C_t` is a normalized weighted mean of written values only if the initialization and interpretation make `P` a weighted sum with matching total mass. Under the displayed recurrences from zero, `C_t=1-∏(1-w_r)` and the value coefficients in `P_t` sum to `C_t`; hence `P_t/C_t` is a convex average of the written `v_j`. If `C_t=0`, normalization is undefined and must be handled separately.

### Additive noise bound

Suppose the implemented position update is

\[
 \widehat P_t=(1-w_t)\widehat P_{t-1}+w_tv_t+\eta_t,
\]

and compare it with the exact recurrence from the same initialization. The error `e_t=\widehat P_t-P_t` satisfies `e_t=(1-w_t)e_{t-1}+η_t`, hence

\[
 ||e_t||≤\Bigl(\prod_{r=1}^t(1-w_r)\Bigr)||e_0||+
 \sum_{j=1}^t\Bigl(\prod_{r=j+1}^t(1-w_r)\Bigr)||η_j||.
\]

If `||η_t||≤η` and all `w_t≥w_min>0`, this is at most the decayed initial error plus `η/w_min`. If some weights can approach zero, a uniform time-independent bound does not follow; the conservative bound for `t` steps is `||e_0||+tη`.

For normalized positions, assume exact and perturbed occupancies satisfy `C,Ĉ≥c_min>0`, and `||P||≤M`. Then

\[
 \left\|\frac{\widehat P}{\widehat C}-\frac{P}{C}\right\|
 ≤\frac{||\widehat P-P||}{c_{min}}+
 \frac{M|\widehat C-C|}{c_{min}^2}.
\]

This follows by adding and subtracting `P/Ĉ` and using `Ĉ,C≥c_min`. Thus normalization can amplify error when occupancy is small; a lower bound on occupancy is required for a uniform normalized error guarantee.

## 9. Scope of the conclusions

The propositions establish (i) the information loss from separating feature and location marginals, (ii) necessary and sufficient linear conditions for an observable binding contrast, (iii) a classical finite-event identifiability result under known distinct phase nodes, and (iv) finite-state, leakage, and numerical limitations. They do not show that a trained architecture realizes the assumed state variables, that its learned dynamics match these equations, or that a benchmark score demonstrates exact binding or retrieval. Those claims require separate empirical evidence and, for implementation claims, a formal connection between the architecture and the recurrence analyzed here.
