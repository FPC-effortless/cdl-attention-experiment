"""Reconstructed, fixed retrospective selection policy for SEARCH-002.

Only the production CLI authenticates the pinned historical input. Calculation
helpers accept synthetic fixtures for tests. No protected evaluation, neural
training, hyperparameter search or prospective resource-saving claim is made.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import itertools
import json
import math
from pathlib import Path
import re

import numpy as np

HERE = Path(__file__).resolve().parent
FEATURE_NAMES = ("parameter_count", "slow_layers", "reflection_layers", "presence_bank", "factor_address")
METRICS = {
    "language_bpb": ("bits_per_byte", "minimize"),
    "four_paired": ("fraction", "maximize"),
    "eight_paired": ("fraction", "maximize"),
    "revision": ("fraction", "maximize"),
    "eight_long": ("fraction", "maximize"),
    "reset": ("fraction", "maximize"),
}
POLICY = {
    "prediction_stage": "pre_run", "primary_family": "cog", "training_regime": "random_full",
    "features": list(FEATURE_NAMES), "ridge_alpha": 10.0,
    "feature_scaling": "training_configurations_only_population_standard_deviation",
    "nearest_neighbor": "one_neighbor_mean_over_equal_distance_ties",
    "parameter_rule": "smallest_parameter_count",
    "selection_ties": "lexicographically_smallest_config_id", "tie_absolute_tolerance": 1e-12,
    "heldout_configurations": 3, "minimum_configurations": 9,
    "minimum_training_configurations": 6, "maximum_folds": 5000,
    "seed_aggregation": "unweighted_mean_of_exact_required_seed_set",
    "hyperparameter_tuning": False, "constant_targets": "no_discrimination_no_success_statistics",
}


class ProtocolError(ValueError):
    pass


def validate_production_input(data):
    """Require the exact canonical extraction of reauthenticated source bytes."""
    import build_dataset
    root = HERE / "sources/search002"
    try:
        verification = build_dataset.verify_snapshot(root)
        raw = (root / "search-comparison.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != build_dataset.SUMMARY_SHA256:
            raise ProtocolError("aggregate changed between authentication and parsing")
        expected = build_dataset.extract(json.loads(raw))
        expected["analysis_protocol_sha256"] = build_dataset.digest(HERE / "PROTOCOL.md")
        canonical = lambda value: json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
        if canonical(data) != canonical(expected):
            raise ProtocolError("input differs from canonical pinned development extraction")
    except (OSError, KeyError, TypeError, ValueError) as error:
        if isinstance(error, ProtocolError):
            raise
        raise ProtocolError(f"source authentication failed: {error}") from error
    return {"canonical_input_verified": True, "analysis_protocol_sha256": expected["analysis_protocol_sha256"],
            "aggregate_sha256": build_dataset.SUMMARY_SHA256, "snapshot": verification}


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate_manifest(data):
    if data.get("schema_version") != 1:
        raise ProtocolError("unsupported schema")
    if any(not isinstance(data.get(k), str) or not data[k] for k in ("study_id", "cohort_id")):
        raise ProtocolError("explicit study and cohort identities required")
    if data.get("feature_names") != list(FEATURE_NAMES):
        raise ProtocolError("feature allowlist mismatch")
    seeds = data.get("required_seeds")
    if (not isinstance(seeds, list) or len(seeds) != 3 or len(set(seeds)) != 3
            or any(type(s) is not int for s in seeds)):
        raise ProtocolError("three distinct integer seeds required")
    specs = data.get("metric_specs")
    if not isinstance(specs, dict) or not specs or set(specs) - set(METRICS):
        raise ProtocolError("only explicit permitted development metrics are allowed")
    for name, spec in specs.items():
        if (not isinstance(spec, dict) or spec.get("unit") != METRICS[name][0]
                or spec.get("direction") != METRICS[name][1]
                or spec.get("role") != "development" or spec.get("protected") is not False
                or not isinstance(spec.get("protocol_id"), str) or not spec["protocol_id"]):
            raise ProtocolError(f"invalid or protected metric contract: {name}")
    if data.get("data_contract", {}).get("official_test_accessed") is not False:
        raise ProtocolError("official TEST must be explicitly excluded")
    if not isinstance(data.get("rows"), list) or not data["rows"]:
        raise ProtocolError("nonempty row inventory required")


def prepare(data):
    """Keep seed groups intact, preserve rejected rows and retain GQA reference."""
    validate_manifest(data)
    seeds = set(data["required_seeds"])
    metrics = set(data["metric_specs"])
    groups, audits = {}, []
    seen_ids = set()
    for index, row in enumerate(data["rows"]):
        config, run_id = row.get("config_id"), row.get("run_id")
        if not isinstance(config, str) or not config or not isinstance(run_id, str) or not run_id:
            raise ProtocolError("row identities must be explicit")
        if run_id in seen_ids:
            raise ProtocolError("duplicate analysis record identity")
        seen_ids.add(run_id)
        if row.get("prediction_stage") != "pre_run" or row.get("cohort_id") != data["cohort_id"]:
            raise ProtocolError("prediction stage or cohort mismatch")
        if row.get("family") not in ("cog", "gqa"):
            raise ProtocolError("unknown model family")
        if type(row.get("seed")) is not int or row["seed"] not in seeds:
            raise ProtocolError("unknown seed")
        source = row.get("source", {})
        if (not re.fullmatch(r"[0-9a-f]{64}", str(source.get("sha256", "")))
                or not re.fullmatch(r"[0-9a-f]{40}", str(source.get("commit", "")))
                or not isinstance(source.get("path"), str) or not source["path"]):
            raise ProtocolError("explicit source provenance is required")
        features, labels = row.get("features"), row.get("labels")
        if (not isinstance(features, dict) or set(features) != set(FEATURE_NAMES)
                or any(not finite(v) for v in features.values()) or features["parameter_count"] <= 0):
            raise ProtocolError("only finite static acquisition features are allowed")
        if not isinstance(labels, dict) or set(labels) != metrics:
            raise ProtocolError("row labels must exactly match the development metric allowlist")
        if any(not finite(v) or v < 0 or (k != "language_bpb" and v > 1) for k, v in labels.items()):
            raise ProtocolError("invalid development outcome")
        reasons = []
        if row.get("status") != "completed":
            reasons.append("failed_or_incomplete_fit")
        if row.get("training_regime") != "random_full":
            reasons.append("incompatible_training_regime")
        reason = row.get("excluded_reason")
        reference = row["family"] == "gqa" and reason in ("reference_only", "gqa_reference_only")
        if reason is not None and not reference:
            reasons.append("declared_exclusion")
        if row["family"] == "gqa" and not reference:
            reasons.append("attention_family_not_primary")
        audit = {"row_index": index, "run_id": run_id, "config_id": config, "seed": row["seed"],
                 "family": row["family"], "status": row.get("status"), "declared_exclusion": reason,
                 "decision": "excluded" if reasons else ("reference_only" if reference else "primary"),
                 "reasons": reasons}
        audits.append(audit)
        groups.setdefault(config, []).append((row, audit))
    primary, references = [], []
    for config, entries in sorted(groups.items()):
        rows = [r for r, _ in entries]
        identities = [r["seed"] for r in rows]
        if len(identities) != len(set(identities)):
            raise ProtocolError("duplicate configuration seed")
        reason = None
        if len(rows) != len(seeds) or set(identities) != seeds:
            reason = "incomplete_seed_group"
        elif any(a["decision"] == "excluded" for _, a in entries):
            reason = "group_contains_ineligible_fit"
        elif len({r["family"] for r in rows}) != 1 or len({r["training_regime"] for r in rows}) != 1:
            raise ProtocolError("mixed configuration recipe")
        elif any(r["features"] != rows[0]["features"] for r in rows):
            raise ProtocolError("static features changed between seeds")
        if reason:
            for _, audit in entries:
                if audit["decision"] != "excluded":
                    audit["reasons"].append(reason)
                    audit["decision"] = "excluded"
            continue
        rows.sort(key=lambda r: r["seed"])
        group = {"config_id": config, "family": rows[0]["family"],
                 "run_ids": [r["run_id"] for r in rows], "seeds": [r["seed"] for r in rows],
                 "features": rows[0]["features"].copy(), "sources": [r["source"] for r in rows],
                 "labels": {name: {"mean": float(np.mean([r["labels"][name] for r in rows])),
                                   "seed_standard_deviation": float(np.std([r["labels"][name] for r in rows], ddof=1))}
                            for name in data["metric_specs"]}}
        (references if rows[0]["family"] == "gqa" else primary).append(group)
    if len(primary) < POLICY["minimum_configurations"]:
        raise ProtocolError("insufficient complete primary configurations for frozen policy")
    return primary, references, audits


def standardize(train, heldout):
    mean = train.mean(axis=0)
    scale = train.std(axis=0, ddof=0)
    scale = np.where(scale == 0, 1.0, scale)
    return (train - mean) / scale, (heldout - mean) / scale


def predict(train_x, train_y, heldout_x):
    x, held = standardize(np.asarray(train_x, dtype=float), np.asarray(heldout_x, dtype=float))
    y = np.asarray(train_y, dtype=float)
    intercept = y.mean()
    coef = np.linalg.solve(x.T @ x + POLICY["ridge_alpha"] * np.eye(x.shape[1]), x.T @ (y - intercept))
    ridge = held @ coef + intercept
    near = []
    for row in held:
        distances = np.sum((x - row) ** 2, axis=1)
        ties = np.isclose(distances, distances.min(), rtol=0, atol=POLICY["tie_absolute_tolerance"])
        near.append(float(y[ties].mean()))
    return {"ridge": ridge, "nearest_neighbor": np.asarray(near)}


def choose(ids, values, direction):
    if direction not in ("minimize", "maximize"):
        raise ProtocolError("unknown direction")
    values = np.asarray(values, dtype=float)
    if len(ids) != len(values) or not len(ids) or not np.all(np.isfinite(values)):
        raise ProtocolError("invalid prediction vector")
    best = values.min() if direction == "minimize" else values.max()
    tied = [i for i, value in enumerate(values)
            if math.isclose(float(value), float(best), rel_tol=0, abs_tol=POLICY["tie_absolute_tolerance"])]
    selected = min(tied, key=lambda i: ids[i])
    return selected, len(tied)


def analyze_metric(groups, name, spec):
    basic = {"unit": spec["unit"], "direction": spec["direction"], "configuration_count": len(groups)}
    y = np.asarray([g["labels"][name]["mean"] for g in groups])
    if np.all(y == y[0]):
        return {**basic, "status": "constant_target_no_discrimination", "constant_value": float(y[0]),
                "interpretation": "Zero regret on a constant target is not selection success."}
    x = np.asarray([[g["features"][f] for f in FEATURE_NAMES] for g in groups], dtype=float)
    ids = [g["config_id"] for g in groups]
    n_held = POLICY["heldout_configurations"]
    if len(groups) - n_held < POLICY["minimum_training_configurations"] or math.comb(len(groups), n_held) > POLICY["maximum_folds"]:
        raise ProtocolError("candidate universe exceeds frozen feasibility bounds")
    sign = 1 if spec["direction"] == "minimize" else -1
    folds = []
    for held_idx in itertools.combinations(range(len(groups)), n_held):
        train_idx = [i for i in range(len(groups)) if i not in held_idx]
        held_idx = list(held_idx)
        held_ids = [ids[i] for i in held_idx]
        predictions = predict(x[train_idx], y[train_idx], x[held_idx])
        observed = y[held_idx]
        oracle = float(observed.min() if sign == 1 else observed.max())
        methods = {}
        for method, estimates in predictions.items():
            selected, n_ties = choose(held_ids, estimates, spec["direction"])
            residual = estimates - observed
            methods[method] = {"selected_config_id": held_ids[selected], "selected_value": float(observed[selected]),
                               "regret": max(0.0, sign * (float(observed[selected]) - oracle)),
                               "tied_best_candidates": n_ties,
                               "predictions": {key: float(v) for key, v in zip(held_ids, estimates)},
                               "prediction_mae": float(np.mean(np.abs(residual))),
                               "prediction_mse": float(np.mean(residual ** 2))}
        selected, n_ties = choose(held_ids, x[held_idx, 0], "minimize")
        methods["smallest_parameter_count"] = {"selected_config_id": held_ids[selected],
                                               "selected_value": float(observed[selected]),
                                               "regret": max(0.0, sign * (float(observed[selected]) - oracle)),
                                               "tied_best_candidates": n_ties}
        methods["uniform_random_exact"] = {"expected_selected_value": float(observed.mean()),
                                           "regret": max(0.0, sign * (float(observed.mean()) - oracle))}
        folds.append({"train_config_ids": [ids[i] for i in train_idx], "heldout_config_ids": held_ids,
                      "oracle_value": oracle, "methods": methods})
    summary = {}
    random_regret = np.asarray([f["methods"]["uniform_random_exact"]["regret"] for f in folds])
    for method in folds[0]["methods"]:
        values = [f["methods"][method] for f in folds]
        regrets = np.asarray([v["regret"] for v in values])
        summary[method] = {"mean_regret": float(regrets.mean()), "median_regret": float(np.median(regrets)),
                           "maximum_regret": float(regrets.max()),
                           "mean_regret_minus_uniform": float(np.mean(regrets - random_regret))}
        if method != "uniform_random_exact":
            summary[method]["folds_with_selection_ties"] = sum(v["tied_best_candidates"] > 1 for v in values)
        if "prediction_mae" in values[0]:
            summary[method]["prediction_mae"] = float(np.mean([v["prediction_mae"] for v in values]))
            summary[method]["prediction_rmse"] = float(np.sqrt(np.mean([v["prediction_mse"] for v in values])))
    return {**basic, "status": "retrospective_descriptive_only", "fold_count": len(folds),
            "folds_are_independent": False, "summary": summary, "folds": folds}


def analyze(data):
    groups, references, audit = prepare(data)
    counts = Counter(a["decision"] for a in audit)
    return {"schema_version": 1, "study_id": data["study_id"], "cohort_id": data["cohort_id"],
            "implementation_status": "reconstructed_from_fixed_transcript_policy_and_recovered_sources",
            "policy": POLICY, "policy_sha256": hashlib.sha256(json.dumps(POLICY, sort_keys=True).encode()).hexdigest(),
            "accounting": {"input_rows": len(audit), "completed_rows": sum(a["status"] == "completed" for a in audit),
                           "failed_or_incomplete_rows": sum(a["status"] != "completed" for a in audit),
                           "primary_rows": counts["primary"], "reference_rows": counts["reference_only"],
                           "excluded_rows": counts["excluded"], "primary_configurations": len(groups),
                           "reference_configurations": len(references),
                           "exclusion_reason_counts": dict(Counter(r for a in audit for r in a["reasons"]))},
            "groups": groups, "references": references, "audit": audit,
            "metrics": {name: analyze_metric(groups, name, spec) for name, spec in data["metric_specs"].items()},
            "limitations": ["Retrospective historical data; no prospective preregistration or savings measurement.",
                            "The 220 overlapping candidate pools are not independent samples.",
                            "Seeds remain within configuration groups; this does not test new-seed transfer.",
                            "The cohort contains twelve related configurations, not twelve architecture families.",
                            "The declared screening horizon does not establish adequate pretraining or convergence.",
                            "No protected TEST ingestion, new neural-model training or architecture promotion."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "evidence/normalized.json")
    parser.add_argument("--output", type=Path, default=HERE / "evidence/selector_results.json")
    args = parser.parse_args()
    raw = args.input.read_bytes()
    data = json.loads(raw)
    verified = validate_production_input(data)
    result = analyze(data)
    result["production_verification"] = verified
    result["provenance_verification"] = {"source_bytes": "pinned_snapshot_reauthenticated",
                                         "raw_json_members": "three_SS_native_native_artifacts_twelve_members",
                                         "checkpoints": "not_loaded_or_replayed"}
    result["input_manifest_sha256"] = hashlib.sha256(raw).hexdigest()
    result["selector_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"accounting": result["accounting"], "metrics": {k: v["status"] for k, v in result["metrics"].items()}}, indent=2))


if __name__ == "__main__":
    main()
