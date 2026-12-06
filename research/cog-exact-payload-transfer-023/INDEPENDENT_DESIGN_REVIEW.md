# Independent design and mathematical review

Reviewed 6 December 2026 by a separate agent before the experiment runner's
trained-checkpoint execution. This is an independent internal design/code
review, not external replication or a learned-outcome review. No protected
TEST generator was called and no training or model inference was performed
for this review.

## Reviewed identities and disposition

| File | SHA-256 at review |
|---|---|
| `PROTOCOL.md` | `d642dacb62d44e9a3c63d173193840d5b96f5d9fab6d8eab229a52ffc0867819` |
| `payload_transfer.py` | `afb747e95de619a544b00cb2d802572380a981ef13803a201218d6941e669944` |
| `protected_ridge.py` | `2f0aff2abf7192fbce3b01d1b0af24c8d0b31ec900934733fe6ba413ecb44a12` |

Also inspected the unchanged 021 `models.py`, `data.py`, `PROTOCOL.md`, and 022
`diagnose_readout021.py`, `bridge021.py`, and `cog021_controls.py` to check the
actual recurrence, query path, protected split definitions, and older controls.

**Disposition:** no blocking mathematical or prospective experimental-design
defect found in the reviewed files. Runner execution, custody verification,
numerical tests, selection sealing, and empirical outcomes remain separate
checks; this review does not certify work that had not run.

## Exact payload transport

For `A_i = I - beta_i k_i k_i^T`, repeated expansion gives

`r^T M_T = r^T A_T ... A_1 M_0 + sum_i beta_i r^T A_T ... A_(i+1) k_i v_i^T`.

The implementation correctly records each coefficient before applying the
current erasure operator to the backward read. It preserves the ordered
product of noncommuting operators and the transformed nonzero initial-memory
term. The independent reconstruction uses actual write residuals and the
telescoping identity

`r^T M_T = r^T M_0 + sum_i beta_i (r^T k_i) (v_i - M_(i-1)^T k_i)^T`.

Those residual coefficients are not original-payload attributions: previous
writes already affect the observed residuals. Maintaining both calculations
is a meaningful cross-check. FP64 algebra on captured FP32 inputs is not
bitwise equality to the rounded FP32 update sequence; the prospective
absolute-error gate and separate traced-logit parity check address different
questions.

Coefficients are signed, need not sum to one, and should not be interpreted
as support probabilities. A useful analytic negative control is
`k_1=(1,0)`, `k_2=(0.8,0.6)`, both gates one, and `r=k_1`: the support scores
prefer record 1 (`1 > 0.8`) while the exact transport coefficients are
`(0.36, 0.8)`. This constructed example explains why correct support selection
does not establish faithful payload transport; it is not checkpoint evidence.

## Query-write isolation

For the last query write, the fixed-read message change is

`delta m_query = beta_q (r^T k_q) [v_q - M_prefix^T k_q]`.

It contains both insertion of the query payload and erasure of prior memory.
Reporting only the query's direct payload contribution would omit potentially
large query-induced loss of source contributions. The implementation records
insertion, erasure, net effect, and the measured before/after message change.

Frozen 021 source keys, payloads, gates, and query read vectors depend on the
current record/query embedding rather than on the matrix. Therefore using
the native query-updated recurrent state with the pre-query matrix read
isolates the matrix write while holding decoder inputs other than the
message fixed. The historical `no_query_write` control skips both recurrent
and matrix updates; the protocol correctly treats it as a different arm.

## Decoder interpretations

Clean source payloads are functions of both key and value embeddings. Feeding
them directly into the trained nonlinear decoder changes the message
distribution and scale. A substitution failure alone neither proves a bad
decoder nor proves that the original memory has irrecoverably lost the value.

The protocol appropriately separates native-head oracle substitutions,
TRAIN-fitted clean-payload probes, and TRAIN-fitted output-head repairs on
native or matrix-only features. Probe success establishes separability only
for that probe class and evaluation distribution. Probe failure is not a
proof of information-theoretic loss. Oracle substitutions use gold positions
offline and cannot be described as deployed bounded-state repairs.

## Protected forward-only fitting

The solver minimizes the stated sum objective in an orthonormal complement
`N` of the protected input directions. With `Z=XN`, stationarity is

`(Z^T Z + lambda I) C = Z^T R`, and `delta W = C^T N^T`.

For positive lambda this is a unique solution on the free subspace. The
implementation uses a solve, handles redundant or empty protection inputs,
and returns zero when protection spans the entire input space. It does not
silently edit a bias; the runner must append and protect the constant feature
as prescribed. Scaling the solution by alpha preserves its null action on
the same subspace, but no longer represents the unscaled objective's exact
minimizer; reporting the multiplier makes that distinction explicit.

The guarantee is local to the edited linear map. With frozen features and
only the final ordered-answer head changed, it preserves those logits on the
protected input span, up to numerical rank decisions and FP32 installation
rounding. It does not preserve every unrelated request. Check both the FP64
constraint residual and actual FP32 anchor logits, and report empirical
holdout regressions separately.

The fixed `1e-7` rank cutoff is prospective. Final LayerNorm features plus a
constant have a near-linear dependency; empirical FP32 rounding can affect
their smallest singular values. The full-anchor-span control can leave only
an ineffective near-null direction. Its free dimension must not be presented
as useful repair capacity without observed prediction changes. Do not alter
the rank threshold after observing validation results.

For the matrix-only path, anchor preservation is relative to that path's
pre-repair logits. The overall retention and improvement comparison should
still use unchanged original native COG as the baseline.

## Split and decision audit

The frozen DEV generator uses original TRAIN pair and layout pools. The
protocol leaves the original held-pair and held-layout pools untouched.
`audit_split_overlap()` must not be reused because it enumerates every TEST
split. Recorded disjoint seeds and family IDs should be supplemented by
actual permitted-input hashes across every counterfactual view, as required.

Selection uses calibration only, includes alpha zero, and fixes tie-breaking.
Each seed's receipt must be sealed before opening its validation or retention
outcomes; failed candidates remain recorded. Original-correct retention
subsets should be defined using the unchanged baseline only. Report request
agreement, original-correct-to-wrong changes, and strict-family regressions.

Sixteen-record calibration informs selection. Consequently sixteen-record
validation is a fresh-family length-shift assessment after calibration at
that length, not completely unseen-length extrapolation. New held-out pairs
or templates within the original TRAIN pool would be held out from repair
fitting only, not from the pretrained backbone. The present protocol makes
no such additional pair/template generalization claim.

The prospective per-seed improvement/retention gates can prioritize a matched
larger-scale training study. They do not qualify a release or establish
real-language capability, sparse-supervision learning, GPU/energy efficiency,
or architectural superiority. Clean-source rescue may motivate improved
address geometry/capacity training even if a deployable output-head repair
fails; it cannot by itself certify a repair. Negative results must not lead
to additional rank or hyperparameter tuning on the sealed validation panel.

## Runner review before outcome inspection

Also reviewed `run_diagnostic.py` at SHA-256
`a1bba16997e70548c9efd2e802a9413f33ea4d9eefca326c2b4f439fe669b2aa`.
No blocking semantic, selection, or data-leakage defect was found in this
static inspection. Specific checks:

- The generator guard accepts only literal TRAIN/DEV split names. No called
  helper enumerates protected TEST panels.
- All three seeds fit and select before validation/retention input generation.
  Selections, model identities, source hashes, and the input audit are sealed
  together; the seal is checked during evaluation.
- TRAIN targets, source-payload probe labels, and hidden features share the
  same view-major flattening. Both roles retain their correct output positions.
- Native and matrix-only feature caches remain distinct. The latter retains
  the native query-updated recurrent state.
- Grid selection uses strict-family counts, then paired-answer counts, then
  smaller alpha and larger gamma. The saved delta already contains alpha;
  validation applies it once.
- Protection is checked after multiplying by selected alpha and after FP32
  installation. The full-anchor-span control is not selected using validation.
- Strict correctness requires both roles in all five dependent views. Family
  outcomes, predictions, and original-correct regressions remain available.
- Source/other-role coefficient gathers use the proper role-specific source
  indices. Unrelated contributions exclude both queried records and the query.
- The actual-input audit permits paired COG/attention reuse within one panel
  while rejecting identical inputs or family IDs across panel namespaces.

An operational parity check is still required between cached repaired logits
and an actually installed cloned model, at batch one and evaluation-batch
sizes, because the FP32 matrix multiplication's shape may affect accumulation
rounding. The main runner's source-manifest guard requires all Python edits
to finish before execution and remain frozen throughout it.
