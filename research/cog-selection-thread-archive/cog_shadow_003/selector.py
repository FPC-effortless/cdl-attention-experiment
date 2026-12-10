"""Authenticated historical ridge for shadow-priority hypotheses only.

No neural training, candidate outcome input, evaluator, scheduler or network API.
Structural compatibility does not establish prospective calibration, adequate
training, scientific capability, or authority to eliminate a candidate.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path


PINNED_NORMALIZED_SHA256 = "38772acb94cc853eb592e1ecd40d4bd0ecc8d8aef8691af93861a784028d747a"
PINNED_COMMIT = "58161d3d9fdbfabe6c8a61a1e0e831fff8a80ce0"
FEATURES = ("parameter_count", "slow_layers", "reflection_layers", "presence_bank", "factor_address")
ALPHA = 10.0
TIE_ATOL = 1e-12
TEMPORAL = {"NN": (0, 0), "SS": (2, 0), "BB": (2, 2)}
CANDIDATE_KEYS = {"config_id", "family", "temporal_pattern", "bank_mode", "address_mode", "parameter_count"}


def canonical_bytes(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"),
                       ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _mean(values):
    return math.fsum(values) / len(values)


def _solve(matrix, rhs):
    """Deterministic small dense solve with partial pivoting; no fitting library."""
    n = len(rhs)
    a = [list(row) + [rhs[i]] for i, row in enumerate(matrix)]
    for column in range(n):
        pivot = max(range(column, n), key=lambda r: abs(a[r][column]))
        _require(abs(a[pivot][column]) > 1e-15, "Singular ridge normal equation")
        a[column], a[pivot] = a[pivot], a[column]
        divisor = a[column][column]
        a[column] = [v / divisor for v in a[column]]
        for row in range(n):
            if row == column:
                continue
            factor = a[row][column]
            a[row] = [x - factor * y for x, y in zip(a[row], a[column])]
    return [a[i][-1] for i in range(n)]


def _fit(rows):
    x = [[r["features"][f] for f in FEATURES] for r in rows]
    y = [r["mean_language_bpb"] for r in rows]
    center = [_mean([row[j] for row in x]) for j in range(len(FEATURES))]
    scale = [math.sqrt(_mean([(row[j] - center[j]) ** 2 for row in x])) for j in range(len(FEATURES))]
    scale = [v if v else 1.0 for v in scale]
    z = [[(value - center[j]) / scale[j] for j, value in enumerate(row)] for row in x]
    intercept = _mean(y)
    matrix = [[math.fsum(row[j] * row[k] for row in z) + (ALPHA if j == k else 0.0)
               for k in range(len(FEATURES))] for j in range(len(FEATURES))]
    rhs = [math.fsum(row[j] * (target - intercept) for row, target in zip(z, y))
           for j in range(len(FEATURES))]
    return {"alpha": ALPHA, "intercept": intercept, "coefficients": _solve(matrix, rhs),
            "center": center, "scale": scale, "scaler_ddof": 0,
            "target": "mean_language_bpb", "intercept_penalized": False}


def build_artifact(normalized_path):
    """Fit the fixed historical model only after exact-source authentication.

    This is a full-prior-data deployment fit, not a rerun of the 220 held-out
    pools. No retrospective or prospective accuracy is assigned to this fit.
    """
    raw = Path(normalized_path).read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == PINNED_NORMALIZED_SHA256,
             "Historical normalized evidence does not match the pinned digest")
    data = json.loads(raw)
    _require(data["feature_names"] == list(FEATURES), "Unexpected historical feature schema")
    _require(data["data_contract"]["official_test_accessed"] is False, "Protected historical data")
    language_spec = data["metric_specs"]["language_bpb"]
    _require(language_spec["protected"] is False and language_spec["role"] == "development",
             "Only historical development language labels are allowed")
    groups = {}
    for row in data["rows"]:
        if row["family"] == "cog" and row["training_regime"] == "random_full" and row["excluded_reason"] is None:
            groups.setdefault(row["config_id"], []).append(row)
    _require(len(groups) == 12, "Pinned twelve-configuration inventory required")
    training_rows, support = [], []
    seeds = sorted(data["required_seeds"])
    for config_id, group in sorted(groups.items()):
        group = sorted(group, key=lambda r: r["seed"])
        _require([r["seed"] for r in group] == seeds, "Complete historical seed groups required")
        _require(all(r["status"] == "completed" and r["features"] == group[0]["features"] for r in group),
                 "Incomplete or inconsistent historical configuration")
        temporal, bank, address = config_id.split("_")
        _require(temporal in TEMPORAL and bank in ("native", "presence") and address in ("native", "factor"),
                 "Unexpected historical factorial cell")
        source_rows = [{"run_id": r["run_id"], "seed": r["seed"], "language_bpb": r["labels"]["language_bpb"]}
                       for r in group]
        training_rows.append({"config_id": config_id, "features": group[0]["features"],
                              "seed_language_rows": source_rows,
                              "mean_language_bpb": _mean([r["language_bpb"] for r in source_rows]),
                              "training_budget": group[0]["training_budget"]})
        support.append({"historical_config_id": config_id, "family": "cog", "temporal_pattern": temporal,
                        "bank_mode": bank, "address_mode": address, "features": group[0]["features"]})
    feature_bounds = {f: {"minimum": min(r["features"][f] for r in training_rows),
                          "maximum": max(r["features"][f] for r in training_rows),
                          "observed_values": sorted({r["features"][f] for r in training_rows})}
                      for f in FEATURES}
    return {"schema": "cog-historical-ridge-v1", "policy_id": "SEARCH002-LANGUAGE-RIDGE-ALPHA10-FULL12-v1",
            "source": {"normalized_sha256": PINNED_NORMALIZED_SHA256, "pinned_commit": PINNED_COMMIT,
                       "cohort_id": data["cohort_id"], "required_seeds": seeds,
                       "language_spec": language_spec, "data_contract": data["data_contract"]},
            "feature_names": list(FEATURES), "feature_bounds": feature_bounds, "structural_support": support,
            "training_rows": training_rows, "fit": _fit(training_rows),
            "authority": {"effect": "priority_only", "early_stopping_authorized": False,
                          "budget_credit_fraction": 0.0, "prospective_calibration_established": False,
                          "adequate_training_established": False, "cross_scale_transfer_established": False},
            "interpretation": "All twelve prior development groups fitted; structural support only; no deployment accuracy or savings measured",
            "tie_policy": {"absolute_tolerance": TIE_ATOL, "resolution": "lexicographic_config_id",
                           "ties_imply_learned_distinction": False}}


def verify_artifact(artifact, normalized_path):
    """Authenticate all artifact contents by reconstructing from the pinned source.

    A checksum supplied alongside an arbitrary model is insufficient. Every
    embedded source row, support cell, fitted value and authority flag must equal
    the deterministic reconstruction. Regenerate with this implementation if a
    platform's numeric results differ; do not relax this admission check.
    """
    _require(isinstance(artifact, dict), "Artifact must be an object")
    expected = build_artifact(normalized_path)
    _require(canonical_bytes(artifact) == canonical_bytes(expected),
             "Artifact differs from independently reconstructed pinned model")
    return expected


def save_artifact(artifact, path, normalized_path):
    verify_artifact(artifact, normalized_path)
    with Path(path).open("xb") as handle:
        handle.write(canonical_bytes(artifact))


def load_artifact(path, normalized_path):
    raw = Path(path).read_bytes()
    artifact = json.loads(raw)
    return verify_artifact(artifact, normalized_path)


def _candidate_assessment(candidate, support):
    _require(isinstance(candidate, dict) and set(candidate) == CANDIDATE_KEYS,
             "Candidates accept only ID and explicit structural declarations; outcome fields are forbidden")
    _require(isinstance(candidate["config_id"], str) and candidate["config_id"].strip(), "Candidate ID required")
    for name in ("family", "temporal_pattern", "bank_mode", "address_mode"):
        _require(isinstance(candidate[name], str), f"{name} must be an explicit string")
    n = candidate["parameter_count"]
    _require(n is None or (type(n) is int and n > 0),
             "Parameter count must be a positive finite integer, or explicit null if unbound")
    reasons = []
    counts = [cell["features"]["parameter_count"] for cell in support.values()]
    if n is None:
        reasons.append("unbound_parameter_count")
    elif not min(counts) <= n <= max(counts):
        reasons.append("parameter_count_outside_observed_range")
    if candidate["family"] != "cog":
        reasons.append("family_not_in_historical_cog_factorial")
    if candidate["temporal_pattern"] not in TEMPORAL:
        reasons.append("unmapped_temporal_mechanism")
    if candidate["bank_mode"] not in ("native", "presence"):
        reasons.append("unmapped_bank_mechanism")
    if candidate["address_mode"] not in ("native", "factor"):
        reasons.append("unmapped_address_mechanism")
    if reasons:
        return {"config_id": candidate["config_id"], "supported": False, "reasons": reasons,
                "features": None, "historical_config_id": None}
    cell_id = "_".join(candidate[k] for k in ("temporal_pattern", "bank_mode", "address_mode"))
    cell = support[cell_id]
    slow, reflection = TEMPORAL[candidate["temporal_pattern"]]
    features = {"parameter_count": n, "slow_layers": slow, "reflection_layers": reflection,
                "presence_bank": int(candidate["bank_mode"] == "presence"),
                "factor_address": int(candidate["address_mode"] == "factor")}
    if features != cell["features"]:
        reasons.append("feature_vector_not_observed_for_declared_factorial_cell")
    return {"config_id": candidate["config_id"], "supported": not reasons, "reasons": reasons,
            "features": features, "historical_config_id": cell_id}


def _rank(predictions):
    remaining, ranking, ties = sorted(predictions), [], []
    while remaining:
        best = min(predictions[cid] for cid in remaining)
        group = sorted(cid for cid in remaining if math.isclose(predictions[cid], best, rel_tol=0, abs_tol=TIE_ATOL))
        if len(group) > 1:
            ties.append(group)
        ranking.extend(group)
        remaining = [cid for cid in remaining if cid not in group]
    return ranking, ties


def rank_candidates(artifact, candidates, normalized_path):
    """Rank compatible declared structures or abstain for the entire cohort.

    Only complete structural-support cohorts receive a ridge order. This does
    not inspect candidate implementation bytes or prove a caller's declarations
    true; that source inspection remains an external binding requirement.
    """
    artifact = verify_artifact(artifact, normalized_path)
    _require(isinstance(candidates, list) and candidates, "Nonempty candidate list required")
    canonical_bytes(candidates)  # Reject non-finite input even before domain checks.
    support = {r["historical_config_id"]: r for r in artifact["structural_support"]}
    assessment = [_candidate_assessment(c, support) for c in candidates]
    ids = [r["config_id"] for r in assessment]
    _require(len(set(ids)) == len(ids), "Candidate IDs must be distinct")
    assessment.sort(key=lambda r: r["config_id"])
    fit = artifact["fit"]
    predictions, ranking, ties, duplicates = None, None, [], []
    compatible = all(r["supported"] for r in assessment)
    if compatible:
        predictions = {}
        feature_groups = {}
        for row in assessment:
            vector = [row["features"][f] for f in FEATURES]
            prediction = fit["intercept"] + math.fsum(
                (v - fit["center"][j]) / fit["scale"][j] * fit["coefficients"][j]
                for j, v in enumerate(vector))
            _require(math.isfinite(prediction), "Nonfinite ridge prediction")
            predictions[row["config_id"]] = prediction
            feature_groups.setdefault(tuple(vector), []).append(row["config_id"])
        ranking, ties = _rank(predictions)
        duplicates = sorted(sorted(group) for group in feature_groups.values() if len(group) > 1)
    provenance = {
        "artifact_sha256": digest(artifact),
        "selector_manifest_sha256": digest(artifact),
        "coefficient_sha256": digest({"feature_names": list(FEATURES), "alpha": fit["alpha"],
                                       "intercept": fit["intercept"], "coefficients": fit["coefficients"],
                                       "target": fit["target"]}),
        "scaler_sha256": digest({"feature_names": list(FEATURES), "center": fit["center"],
                                  "scale": fit["scale"], "ddof": fit["scaler_ddof"]}),
        "historical_source_sha256": PINNED_NORMALIZED_SHA256,
        "training_source_sha256": PINNED_NORMALIZED_SHA256,
        "training_source_manifest_sha256": digest(artifact["source"]),
        "candidate_manifest_sha256": digest(sorted(candidates, key=lambda c: c["config_id"])),
        "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    result = {"schema": "cog-ridge-priority-v1", "policy_id": artifact["policy_id"],
              "status": "ranked_structural_support_only" if compatible else "abstain_out_of_domain",
              "ranking": ranking, "predictions_language_bpb": predictions,
              "candidate_assessment": assessment, "tie_groups": ties, "duplicate_feature_groups": duplicates,
              "provenance": provenance, "effect": "priority_only", "early_stopping_authorized": False,
              "budget_credit_fraction": 0.0, "prospective_calibration_established": False,
              "candidate_source_implementation_verified": False,
              "claim_limit": "Historical structural support is not calibration for a new training horizon, corpus, family or scale"}
    result["decision_sha256"] = digest(result)
    return result
