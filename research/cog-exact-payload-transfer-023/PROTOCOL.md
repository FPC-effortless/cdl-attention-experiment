# COG-EXACT-PAYLOAD-023 — prospective development diagnostic

Prepared 6 December 2026, before executing this continuation's trained-checkpoint diagnostics or fitting repairs.

## Scope and custody

Implement the [5 December exact-payload handoff](https://github.com/FPC-effortless/cdl-attention-experiment/pull/162#issuecomment-7447495068).
Use the immutable COG-021 source at `30c78e181d5de60c13d2c7fa3d92ef2beab8993a`,
and the three terminal full-contributor-label COG checkpoints (10007, 10009, 10037).
Matched attention checkpoints from the same archive are unchanged references.
The containing PR-162 source is `03c0bd06b9f866d5967905f51b98fcec5dbd9da1`.
Verify all 27 parts, the original archive SHA-256
`ad322ec2abc9d01f08f5a1153456684406bfaf622d659b93e12beb02f53396d1`,
all 214 member hashes, and selected checkpoint hashes before safe weights-only loading.
Original sources, results, checkpoints, and protocols remain unchanged.

This is a new development diagnostic and closed-form output-head fitting study.
No backbone/gradient training, protected TEST generation/evaluation, GPU experiment,
energy claim, architecture promotion, or deployment is included. Byte hashing of
the preserved archive does not semantically inspect its historical test results.

## Exact transfer and causal controls

For observed normalized key `k_i`, payload `v_i`, and gate `beta_i`,
`M_i = (I-beta_i k_i k_i^T) M_(i-1) + beta_i k_i v_i^T`.
For each actual query read `r`, initialize `a=r` and work backward. Record
`c_i=beta_i <a,k_i>` **before** updating `a <- a-c_i k_i`.
Reconstruction is `a_final^T M_0 + sum_i c_i v_i`. These signed coefficients
are not attention probabilities. A separate sum using actual write residuals
checks the native read independently. Use FP64 algebra on observed FP32 tensors;
rounding-level mismatch with the executed FP32 recurrence is expected.

Include the query as the last write. At fixed native read, its net effect is
`beta_q <r,k_q> (v_q - M_prefix^T k_q)`: report insertion, erasure, and their sum.
The matrix-only no-query-write arm retains the original updated recurrent state,
query/read vectors, combination gate and decoder. The historical full no-query-write
arm changes the recurrent state too and is reported separately.

Frozen inference arms: native; matrix-only no-query-write; historical full no-query-write;
zero messages; swapped messages; oracle clean source payloads; oracle selected term only;
oracle removal of unrelated-record terms. The latter three use gold contributor positions
offline and are explicitly nondeployable diagnostics. No oracle enters a repaired model.

Report selected signed coefficient, other queried-record contribution, unrelated
contribution, query insertion/erasure, clean-payload cosine/error, and their association
with answer correctness. Exact decomposition is conditional on observed activations,
not a claim of input-independent causal attribution. Clean payloads depend on key identity
as well as value; substitution failures alone do not prove an information-theoretic loss.

## Splits fixed before fitting

All families use the unchanged 021 generator and all five views. Each base family and
its views belong to one panel only. Ordinary DEV uses original TRAIN pairs/layouts;
it is not an original held-pair/layout test. Do not call helpers that enumerate TEST.

For model seed `s`:

| Panel | Generator split / seed | Families | Record counts | Permitted use |
|---|---|---:|---|---|
| Historical replay | dev / s+300001 | 128 | 8,16 | Reproduce published development counts only |
| Repair fit | train / s | 2048 | 8 | Fit output-head residuals and value probes; original base histories were in training |
| Protection anchors | train / s+4300001 | 128 | 8 | Select first 16 base rows with correct native ordered answers, using TRAIN only |
| Calibration | dev / s+1300001 | 256 | 8,16 | Choose a fixed-grid repair setting |
| Validation | dev / s+2300001 | 256 | 8,16 | Open only after selection receipt is sealed |
| Retention | dev / s+3300001 | 256 | 8,16 | Report accuracy, original-correct regressions, prediction/logit changes after selection |

Protection-anchor selection uses native outputs for each feature path separately.
Require 16 usable anchors. Protect full logits on those exact augmented feature vectors;
do not imply protection of the entire unrelated task distribution.
Also evaluate a full-anchor-span protection control to expose a saturated constraint.
Check cross-panel family IDs and actual inference-input hashes, including all five
counterfactual views. TRAIN and DEV seeds alone are not accepted as a disjointness proof.

## Forward-only repairs

Edit only `model.read` (32 to 16 output logits, including bias), leaving all other
parameters unchanged. Let X be final normalized hidden features with a constant column.
Use two frozen feature paths: native and matrix-only no-query-write. The latter is a
separate inference mechanism, not a numerically equivalent optimization.

For each role use desired logits `4*(one_hot(value)-1/8)` and residual
`R = desired_logits - original_logits`. This target scale is fixed, not chosen from
validation or TEST. Solve in FP64 the SUM objective
`||X deltaW^T-R||_F^2 + lambda ||deltaW||_F^2`.
For protected directions Q, choose N spanning their orthogonal complement and solve
`C=(N^T X^T X N+lambda I)^-1 N^T X^T R`, `deltaW=C^T N^T`.
Bias is covered by the appended constant feature. Fix the relative rank cutoff to
`1e-7` for these empirical FP32 feature anchors; report singular values/rank.

Candidate grids: `lambda = n_rows * gamma`, gamma in `{0.0001, 0.01, 1}`;
update multiplier alpha in `{0,0.25,0.5,1}`. Fit on the same 10,240 TRAIN request rows
(2,048 families times five views), always eight records. For each feature path, select
unprotected and 16-anchor-protected variants using the combined 8+16-record calibration
strict family count, then ordered-pair count, then smaller alpha, then larger gamma.
Always retain alpha=0. Write the selected settings and hashes before validation access.
Selection is per original seed. Report every calibration candidate, including failures.

Full-anchor-span control uses all 128 base anchor vectors, fixed gamma=0.01 and alpha=1.
It is reported without selection. Exact preservation applies at the edited layer only;
measure `||deltaW Q||` in FP64 and actual protected logits after FP32 weight addition.

A separate shared linear value probe is fit on clean TRAIN source payloads with an
appended constant and fixed gamma=0.001. Evaluate it on clean selected payloads and
actual retrieved messages. This is a limited linear-separability diagnostic, not a
replacement architecture or proof that nonlinear decoding cannot succeed.

## Measures, costs, and promotion

Primary: both ordered answers correct in every one of five views (strict family).
Also report base ordered pair, all-view individual/pair accuracy, aggregate accuracy,
native support correctness, and original-correct retention regressions per seed.
Preserve per-family paired outcomes. Exploratory paired bootstrap resamples families
within the three fixed seeds; it does not establish broad seed-population confidence.

Engineering gates: unchanged-original hashes; bitwise traced native logits; source-pinned
checkpoint loading; algebra reconstruction <=2e-5 absolute in FP32; FP64 analytic checks;
query insertion+erasure identity; continuation/restoration parity; constrained-ridge
stationarity/protection including redundant and full-rank Q. Fail closed on nonfinite
values or parity failures. No tolerance adjustment based on outcomes.

Measure one-thread CPU batch-one complete requests (prefill plus answer), prefill, answer,
logical/backing state, and restoration parity for native, selected deployed candidates,
and unchanged attention at 8/16 records. Use 8 warmups and 40 randomized paired rounds;
exclude data generation, model load and offline diagnostic trace storage. Report raw times.
Do not infer GPU speed, token decoding, energy, or original T4 comparability.

A repair warrants a matched larger-scale training experiment only if each seed improves
16-record validation strict accuracy by >=5 percentage points, with no >1 percentage
point regression at eight records on validation or retention; protection checks must pass.
Passing is permission to prioritize a controlled experiment, not model qualification.
Clean-payload rescue with poor native transport instead prioritizes address/capacity/
interference training. Query-write training is prioritized only if the isolated mechanism
consistently helps; a protected head that does not improve is not promoted by its algebra.
Real-language transfer and matched backbone retraining remain unmeasured in this study.
