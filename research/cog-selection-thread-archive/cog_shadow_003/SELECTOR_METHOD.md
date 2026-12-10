# Historical ridge adapter: supported use and abstention

Date: 10 December 2026. Status: implemented and tested offline; **no real campaign bound, no neural-model training, no pruning authority**.

## What changed

The earlier shadow harness accepted a caller-supplied ordering without proving that it came from the declared ridge coefficients. `selector.py` now supplies a reproducible historical language ridge and a structural-domain guard. It reconstructs the fit from authenticated historical development evidence and produces the ordering and provenance hashes that a separate campaign bridge can bind to its shadow commitment.

The source is the exact normalized development file from COG-SURROGATE-001 at commit `58161d3d9fdbfabe6c8a61a1e0e831fff8a80ce0`, SHA256 `38772acb94cc853eb592e1ecd40d4bd0ecc8d8aef8691af93861a784028d747a`. An unchanged copy is in `selector_fixtures/normalized.json`. The file includes prior development evidence only; the adapter extracts language labels from the twelve primary COG configurations, retaining all three historical seeds in each group. GQA reference rows, mixed-oracle controls and cognitive labels are not fitted targets. [Pinned report](https://github.com/FPC-effortless/cdl-attention-experiment/blob/58161d3d9fdbfabe6c8a61a1e0e831fff8a80ce0/research/cog-surrogate-001/REPORT.md).

## Fit and interpretation

The model uses the original five features, population-standard-deviation scaling, an unpenalized intercept and fixed ridge penalty 10. Each training target is the mean prior language BPB over seeds 9501, 9511 and 9529. The fit is:

\[
z_j=(x_j-\mu_j)/s_j,\qquad
\hat\beta=(Z^T Z+10I)^{-1}Z^T(y-\bar y),\qquad
\hat y=\bar y+z^T\hat\beta.
\]

| Feature | Historical minimum | Historical maximum | Standardized coefficient |
|---|---:|---:|---:|
| Allocated parameters | 1,075,982 | 1,077,494 | −0.003117460334 |
| Slow layers | 0 | 2 | +0.002183815013 |
| Reflection layers | 0 | 2 | +0.003168252949 |
| Presence-bank flag | 0 | 1 | +0.003127932296 |
| Factor-address flag | 0 | 1 | +0.000148520408 |

The intercept is 2.070438600583197 BPB. These are coefficients of a correlated structural predictor fitted to one screening cohort. They are not causal architectural effects. Full scaler values, coefficients, seed labels, structural support, and the historical exposure are recorded in `selector_outputs/executed/historical_ridge.json`.

This fits all twelve **prior** groups for possible future priority use. It differs from the historical evaluation, where each three-configuration pool was excluded from fitting. The original 66.4% held-out language-regret reduction is not a measured performance estimate for this full-data deployment fit, for a longer horizon, or for a new architecture family. No new held-out accuracy score is assigned here.

The hypothetical repeat ordering places the four BB cells at positions 9–12. This is descriptive output from the full historical fit, not a fresh model comparison. Because these cells are memory-centric, the result reinforces the need to reserve completion of every arm before using even a priority policy. Scheduling them later must not become implicit cancellation when a budget expires.

## Domain rule

The input schema admits only these six fields:

```json
{
  "config_id": "future_candidate_identity",
  "family": "cog",
  "temporal_pattern": "NN",
  "bank_mode": "native",
  "address_mode": "native",
  "parameter_count": 1077488
}
```

The adapter derives the five features from explicit structural declarations and checks the **exact observed feature vector for that factorial cell**. Coordinate-wise range membership is insufficient: a parameter count observed in another cell does not make a new combination supported. Future endpoint labels and other undeclared fields are rejected. Positive integer parameter counts are required for ranking; explicit `null` records an unbound count and causes abstention. Nonfinite, boolean, fractional, negative and zero counts are errors.

If any candidate is unsupported or unbound, the entire cohort receives `abstain_out_of_domain`, `ranking:null`, and no predictions. The bridge must not remove the unsupported arm and silently reinterpret the smaller set as the original comparison. Random scheduling remains a separately labeled control or fallback; an abstention is not a random result attributed to ridge.

For structurally compatible inputs, status is deliberately `ranked_structural_support_only`. It means the declarations match the observed structure vocabulary. It does not establish that the declarations truthfully describe implementation bytes, that a new source or optimizer is compatible, or that the relationship persists after adequate training. Independent source verification and scientific campaign admission remain necessary.

## Executed checks against the proposed comparison and larger scales

| Declared candidate/probe | Parameter count | Guard result |
|---|---:|---|
| STRUCTURE-003 Native all-H | 16,996,100 | Abstain: unrepresented temporal mechanism and parameter scale |
| STRUCTURE-003 rotation | 16,998,404 | Abstain: unrepresented temporal mechanism and parameter scale |
| STRUCTURE-003 anisotropic | 16,998,404 | Abstain: unrepresented temporal mechanism and parameter scale |
| Intended STRUCTURE-003 GQA | Unbound | Abstain: missing count and unrepresented attention family/mechanisms |
| Synthetic known-pattern probes at 100M, 300M, 500M, 1B and 2B | Stated scenario values | Abstain: counts outside the historical scale |

The first three parameter counts and scope come from [issue #174](https://github.com/FPC-effortless/cdl-attention-experiment/issues/174) and its [pinned structure factory](https://github.com/FPC-effortless/cdl-attention-experiment/blob/21f6b21bd031d5aff58ab6c9a16724047d8a88a5/research/cog-structure-001/structure.py), also preserved in the preceding campaign assessment. The GQA count is intentionally left unknown; no implementation or benchmark was invented for it. These rows exercise the guard with planning metadata, not new model outcomes. The five larger counts are labeled synthetic domain probes and say nothing about actual larger-model performance.

The complete proposed four-arm set therefore abstains. The implementation provides no hidden mapping from all-H to NN, and no extrapolated 100M–2B BPB estimates. Those studies need a separately specified representation and calibration evidence; changing features after observing their endpoints would be a new policy, not validation of the historical one.

## Ties and ordering

Prediction ties within absolute tolerance `1e-12` are resolved by a predeclared lexicographic candidate ID order. Duplicate feature groups and all prediction tie groups are reported explicitly. An identical-feature tie does not imply that ridge learned a preference between the mechanisms. Candidate inventory order does not change the returned decision or digest. IDs should themselves be committed before outcomes can influence a tie-break.

## Authentication and integration

```python
from selector import build_artifact, load_artifact, rank_candidates, save_artifact

artifact = build_artifact(pinned_normalized_path)
save_artifact(artifact, new_artifact_path, pinned_normalized_path)
artifact = load_artifact(new_artifact_path, pinned_normalized_path)
result = rank_candidates(artifact, declared_candidates, pinned_normalized_path)
# A separate admission bridge may pass result["ranking"] to the shadow lock
# only for the complete supported cohort and after all campaign gates pass.
```

`verify_artifact` reconstructs every source row, support cell, scaler, coefficient and authority flag from the authenticated source. A newly calculated checksum of caller-modified coefficients is insufficient: changed coefficients, labels, scaling, support, source metadata or authority flags fail verification. The small dense solver uses deterministic standard-library arithmetic; an independent NumPy implementation checks the equations. An environment yielding different exact serialized fit values must regenerate and review the artifact, rather than weaken the identity check.

All JSON hashes use sorted keys, compact separators, unescaped Unicode, no nonfinite numbers, a trailing newline and UTF-8. The returned provenance includes:

- `artifact_sha256` and `selector_manifest_sha256`: the same complete verified model artifact digest.
- `coefficient_sha256`: feature order, alpha, intercept, coefficients and target.
- `scaler_sha256`: feature order, center, scale and population variance convention.
- `training_source_sha256`: the exact historical normalized file digest.
- `training_source_manifest_sha256`: the authenticated historical source metadata digest. This is **not** the future campaign's implementation manifest.
- `candidate_manifest_sha256`: canonical candidate inventory sorted by ID.
- `implementation_sha256`: the current adapter file bytes.

The returned decision has its own canonical digest, computed before adding that digest field. These hashes support identity checks; they do not create an independent timestamp or prove scientific adequacy. The parent bridge retains responsibility for the actual campaign's source/data/recipe hashes, all-arm reservation, frozen gates, endpoint isolation and independent commitment record.

## Verification and resource scope

The final selector suite passed **26 tests in 0.168 seconds**. It covers source authentication, full seed grouping, an independent numerical solve, forged artifacts, future-label rejection, invalid values, unknown mechanisms/families/scales, whole-cohort abstention, deterministic ties and preservation of priority-only authority. These are software checks, not trained models. Production code uses the Python standard library; only the independent numerical test requires NumPy.

The executed example runner authenticated and fitted the historical model, then checked four input sets. The five recorded phases totaled approximately **0.00711 wall-seconds** and **0.00710 process CPU-seconds** in this environment. They exclude interpreter startup and output serialization. Whole-process peak resident memory was 11,008 KiB on Linux; it is not incremental allocation by the selector. Energy and currency cost were not measured. These single-process observations establish inexpensive local execution in this instance, not a training-time or cash-saving percentage.

Reproduce into a new directory:

```bash
python -m unittest test_selector -v
python selector_outputs/reproduce.py /tmp/cog_selector_fresh_output
```

The original historical evidence, previous shadow package and active campaigns were not changed. No protected evaluation was opened. No neural training or GPU execution was launched. Every output retains zero budget credit and no established prospective calibration.
