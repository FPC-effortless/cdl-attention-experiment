"""Static SEARCH-002 replay; no model training or protected evaluation access.

The production entry authenticates the historical normalized development file.
The pure helpers admit synthetic fixtures so boundary and leakage tests can be
run without changing historical bytes. All new policies are retrospective.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

PINNED_NORMALIZED_SHA256 = "38772acb94cc853eb592e1ecd40d4bd0ecc8d8aef8691af93861a784028d747a"
FEATURES = ("parameter_count", "slow_layers", "reflection_layers", "presence_bank", "factor_address")
METRICS = {
    "language_bpb": ("bits_per_byte", "minimize"),
    "four_paired": ("fraction", "maximize"),
    "eight_paired": ("fraction", "maximize"),
    "revision": ("fraction", "maximize"),
    "eight_long": ("fraction", "maximize"),
    "reset": ("fraction", "maximize"),
}
VARIABLE_METRICS = ("language_bpb", "eight_long", "reset")
POLICIES = ("ridge_top1", "ridge_top2", "diverse_top2", "random_top1", "random_top2", "smallest_top1")
TEMPORAL_CLASSES = ("NN", "SS", "BB")
RIDGE_ALPHA = 10.0
TIE_ATOL = 1e-12


class StaticProtocolError(ValueError):
    """A protected boundary or static replay contract was violated."""


def _finite(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def temporal_class(features: dict) -> str:
    """Classify by permitted structural features, never by observed outcomes."""
    pairs = {(0, 0): "NN", (2, 0): "SS", (2, 2): "BB"}
    pair = (features["slow_layers"], features["reflection_layers"])
    if pair not in pairs:
        raise StaticProtocolError(f"unsupported historical temporal structure: {pair}")
    return pairs[pair]


def prepare_data(data: dict) -> tuple[list[dict], dict]:
    """Validate the approved manifest and preserve complete configuration groups."""
    if data.get("schema_version") != 1 or not data.get("cohort_id"):
        raise StaticProtocolError("unsupported schema or missing cohort")
    if data.get("feature_names") != list(FEATURES):
        raise StaticProtocolError("static feature allowlist mismatch")
    seeds = data.get("required_seeds")
    if (not isinstance(seeds, list) or len(seeds) != 3 or len(set(seeds)) != 3
            or any(type(s) is not int for s in seeds)):
        raise StaticProtocolError("exactly three distinct seed identities required")
    specs = data.get("metric_specs", {})
    if set(specs) != set(METRICS):
        raise StaticProtocolError("development metric allowlist mismatch")
    for metric, (unit, direction) in METRICS.items():
        spec = specs[metric]
        if (spec.get("unit") != unit or spec.get("direction") != direction
                or spec.get("protected") is not False or spec.get("role") != "development"
                or not spec.get("protocol_id")):
            raise StaticProtocolError(f"invalid or protected metric: {metric}")
    if data.get("data_contract", {}).get("official_test_accessed") is not False:
        raise StaticProtocolError("official TEST must be explicitly excluded")
    rows = data.get("rows")
    if not isinstance(rows, list) or not rows:
        raise StaticProtocolError("nonempty row inventory required")
    groups: dict[str, list] = {}
    excluded = []
    seen = set()
    for row in rows:
        rid, cid = row.get("run_id"), row.get("config_id")
        if not isinstance(rid, str) or not rid or not isinstance(cid, str) or not cid or rid in seen:
            raise StaticProtocolError("missing or duplicate row identity")
        seen.add(rid)
        if row.get("cohort_id") != data["cohort_id"] or row.get("prediction_stage") != "pre_run":
            raise StaticProtocolError("incompatible cohort or prediction stage")
        if type(row.get("seed")) is not int or row["seed"] not in seeds:
            raise StaticProtocolError("unknown seed")
        features, labels = row.get("features", {}), row.get("labels", {})
        if set(features) != set(FEATURES) or any(not _finite(x) for x in features.values()):
            raise StaticProtocolError("static feature allowlist mismatch or nonfinite feature")
        if features["parameter_count"] <= 0:
            raise StaticProtocolError("invalid parameter count")
        if set(labels) != set(METRICS):
            raise StaticProtocolError("development label allowlist mismatch")
        if any(not _finite(x) or x < 0 or (m != "language_bpb" and x > 1)
               for m, x in labels.items()):
            raise StaticProtocolError("invalid development label")
        if row.get("family") not in ("cog", "gqa"):
            raise StaticProtocolError("unknown historical family")
        primary = (row["family"] == "cog" and row.get("training_regime") == "random_full"
                   and row.get("excluded_reason") is None)
        if not primary:
            excluded.append({"run_id": rid, "family": row["family"],
                             "reason": row.get("excluded_reason") or "not_primary"})
            continue
        if row.get("status") != "completed":
            raise StaticProtocolError("primary configuration contains an incomplete fit")
        groups.setdefault(cid, []).append(row)
    result = []
    for cid, group in sorted(groups.items()):
        if sorted(r["seed"] for r in group) != sorted(seeds):
            raise StaticProtocolError("primary configuration must retain its exact complete seed group")
        if any(r["features"] != group[0]["features"] for r in group):
            raise StaticProtocolError("static features differ across seeds")
        result.append({"config_id": cid, "features": group[0]["features"].copy(),
                       "temporal_class": temporal_class(group[0]["features"]),
                       "seeds": sorted(seeds),
                       "seed_labels": {r["seed"]: r["labels"].copy() for r in group},
                       "training_budget": group[0].get("training_budget", {}).copy()})
    if len(result) < 9:
        raise StaticProtocolError("at least nine complete primary configurations required")
    return result, {"input_rows": len(rows), "primary_rows": len(result) * len(seeds),
                    "primary_configurations": len(result), "excluded_or_reference_rows": len(excluded),
                    "excluded_or_reference_inventory": excluded, "required_seeds": sorted(seeds)}


def feature_view(groups: list[dict]) -> list[dict]:
    """A narrow selector view deliberately omits every candidate outcome."""
    return [{"config_id": g["config_id"], "features": g["features"].copy()} for g in groups]


def mean_labels(groups: list[dict], metric: str, seeds: list[int] | None = None) -> np.ndarray:
    return np.asarray([np.mean([g["seed_labels"][s][metric] for s in (seeds or g["seeds"])])
                       for g in groups], dtype=float)


def _matrix(view: list[dict]) -> np.ndarray:
    if not view or len({r.get("config_id") for r in view}) != len(view):
        raise StaticProtocolError("nonempty distinct candidate identities required")
    for row in view:
        if set(row) != {"config_id", "features"} or set(row["features"]) != set(FEATURES):
            raise StaticProtocolError("selector accepts only explicit static features and tie-break identity")
        if not isinstance(row["config_id"], str) or not row["config_id"]:
            raise StaticProtocolError("invalid candidate identity")
    x = np.asarray([[r["features"][f] for f in FEATURES] for r in view], dtype=float)
    if not np.isfinite(x).all():
        raise StaticProtocolError("nonfinite static feature")
    return x


def ridge_predictions(train_view: list[dict], train_labels: list | np.ndarray,
                      candidate_view: list[dict]) -> dict[str, float]:
    """Fit alpha=10 ridge with a train-fold-only scaler and free intercept."""
    x, held = _matrix(train_view), _matrix(candidate_view)
    if {r["config_id"] for r in train_view} & {r["config_id"] for r in candidate_view}:
        raise StaticProtocolError("training and candidate configurations overlap")
    y = np.asarray(train_labels, dtype=float)
    if y.shape != (len(x),) or not np.isfinite(y).all():
        raise StaticProtocolError("invalid training labels")
    center, scale = x.mean(axis=0), x.std(axis=0, ddof=0)
    scale = np.where(scale == 0, 1.0, scale)
    x, held = (x - center) / scale, (held - center) / scale
    intercept = y.mean()
    beta = np.linalg.solve(x.T @ x + RIDGE_ALPHA * np.eye(x.shape[1]), x.T @ (y - intercept))
    return {r["config_id"]: float(v) for r, v in zip(candidate_view, held @ beta + intercept)}


def _rank(ids: list[str], values: dict[str, float], direction: str) -> list[str]:
    if direction not in ("minimize", "maximize"):
        raise StaticProtocolError("unknown direction")
    remaining, order = list(ids), []
    while remaining:
        best = (min if direction == "minimize" else max)(values[cid] for cid in remaining)
        chosen = min(cid for cid in remaining
                     if math.isclose(values[cid], best, rel_tol=0, abs_tol=TIE_ATOL))
        order.append(chosen)
        remaining.remove(chosen)
    return order


def decide_static(train_view: list[dict], train_labels: list | np.ndarray,
                  candidate_view: list[dict], policy: str,
                  direction: str = "minimize") -> dict:
    """Make a shortlist distribution without any held-out outcomes.

    Exact random enumerates unordered subsets rather than sampling seeds. For
    two candidates, diversity reserves the second slot for another temporal
    structure when one exists, ordered by the same ridge predictions.
    """
    _matrix(candidate_view)
    if policy not in POLICIES:
        raise StaticProtocolError("unknown static policy")
    ids = sorted(r["config_id"] for r in candidate_view)
    k = 2 if policy.endswith("top2") else 1
    if k > len(ids):
        raise StaticProtocolError("shortlist exceeds candidate pool")
    if policy.startswith("random"):
        subsets = list(itertools.combinations(ids, k))
        return {"shortlists": [{"ids": list(s), "probability": 1.0 / len(subsets)} for s in subsets],
                "predictions": None, "shortlist_size": k}
    features = {r["config_id"]: r["features"] for r in candidate_view}
    if policy == "smallest_top1":
        estimates = {cid: features[cid]["parameter_count"] for cid in ids}
        order = _rank(ids, estimates, "minimize")
    else:
        estimates = ridge_predictions(train_view, train_labels, candidate_view)
        order = _rank(ids, estimates, direction)
    selected = order[:k]
    if policy == "diverse_top2":
        first_class = temporal_class(features[order[0]])
        alternatives = [cid for cid in order[1:] if temporal_class(features[cid]) != first_class]
        if alternatives:
            selected = [order[0], alternatives[0]]
    return {"shortlists": [{"ids": selected, "probability": 1.0}],
            "predictions": estimates, "shortlist_size": k}


def _pareto_ids(values: dict[str, dict[str, float]]) -> list[str]:
    """Descriptive frontier over the three varying development diagnostics."""
    ids, vectors = list(values), {}
    for cid, row in values.items():
        vectors[cid] = np.asarray([row["language_bpb"], -row["eight_long"], -row["reset"]])
    return sorted(cid for cid in ids if not any(
        np.all(vectors[other] <= vectors[cid]) and np.any(vectors[other] < vectors[cid])
        for other in ids if other != cid))


def adjudicate(decision: dict, candidate_groups: list[dict],
               adjudication_seeds: list[int] | None = None) -> dict:
    """Score frozen shortlists; endpoint labels are first exposed here.

    Best-available memory regret is *coverage*, not a language-selected model's
    capability. The language-finalist diagnostic reports that separate outcome.
    """
    values = {g["config_id"]: {m: float(mean_labels([g], m, adjudication_seeds)[0])
                               for m in VARIABLE_METRICS} for g in candidate_groups}
    classes = {g["config_id"]: g["temporal_class"] for g in candidate_groups}
    frontier = set(_pareto_ids(values))
    metrics = {m: {"best_available_regret": 0.0, "best_available_value": 0.0,
                   "language_finalist_regret": 0.0, "language_finalist_value": 0.0,
                   "winner_retained_probability": 0.0} for m in VARIABLE_METRICS}
    temporal = {c: {"available_candidates": sum(t == c for t in classes.values()),
                    "expected_retained_candidates": 0.0, "any_retained_probability": 0.0}
                for c in TEMPORAL_CLASSES}
    pareto = {"available_candidates": len(frontier), "expected_retained_candidates": 0.0,
              "any_retained_probability": 0.0, "all_retained_probability": 0.0}
    probabilities = [s["probability"] for s in decision["shortlists"]]
    if not probabilities or any(p <= 0 or not math.isfinite(p) for p in probabilities):
        raise StaticProtocolError("invalid shortlist probability")
    if not math.isclose(sum(probabilities), 1.0, rel_tol=0, abs_tol=1e-10):
        raise StaticProtocolError("shortlist probabilities must sum to one")
    for subset in decision["shortlists"]:
        ids, p = subset["ids"], subset["probability"]
        if not ids or len(ids) != len(set(ids)) or set(ids) - set(values):
            raise StaticProtocolError("invalid adjudication shortlist")
        language_finalist = _rank(ids, {cid: values[cid]["language_bpb"] for cid in ids}, "minimize")[0]
        for m in VARIABLE_METRICS:
            minimize = METRICS[m][1] == "minimize"
            best = min if minimize else max
            oracle = best(v[m] for v in values.values())
            selected_best = best(values[cid][m] for cid in ids)
            actual = values[language_finalist][m]
            sign = 1 if minimize else -1
            metrics[m]["best_available_regret"] += p * max(0.0, sign * (selected_best - oracle))
            metrics[m]["language_finalist_regret"] += p * max(0.0, sign * (actual - oracle))
            metrics[m]["best_available_value"] += p * selected_best
            metrics[m]["language_finalist_value"] += p * actual
            metrics[m]["winner_retained_probability"] += p * float(any(
                math.isclose(values[cid][m], oracle, rel_tol=0, abs_tol=TIE_ATOL) for cid in ids))
        for c in TEMPORAL_CLASSES:
            count = sum(classes[cid] == c for cid in ids)
            temporal[c]["expected_retained_candidates"] += p * count
            temporal[c]["any_retained_probability"] += p * (count > 0)
        count = len(set(ids) & frontier)
        pareto["expected_retained_candidates"] += p * count
        pareto["any_retained_probability"] += p * (count > 0)
        pareto["all_retained_probability"] += p * (count == len(frontier))
    return {"metrics": metrics, "temporal_classes": temporal, "pareto": pareto}


def _summarize(folds: list[dict]) -> dict:
    summary = {}
    for policy in POLICIES:
        all_scores = [f["policies"][policy]["adjudication"] for f in folds]
        metrics = {m: {name: float(np.mean([s["metrics"][m][name] for s in all_scores]))
                        for name in all_scores[0]["metrics"][m]} for m in VARIABLE_METRICS}
        temporal = {}
        for c in TEMPORAL_CLASSES:
            rows = [s["temporal_classes"][c] for s in all_scores]
            present = [r for r in rows if r["available_candidates"] > 0]
            availability = sum(r["available_candidates"] for r in rows)
            temporal[c] = {
                "pool_count_present": len(present),
                "fraction_of_pools_present": len(present) / len(rows),
                "probability_class_retained_given_present": float(np.mean(
                    [r["any_retained_probability"] for r in present])) if present else None,
                "candidate_inclusion_rate_given_available": sum(r["expected_retained_candidates"] for r in rows)
                    / availability if availability else None,
            }
        pareto = {"mean_fraction_retained": float(np.mean([
                       s["pareto"]["expected_retained_candidates"] / s["pareto"]["available_candidates"]
                       for s in all_scores])),
                  "probability_any_retained": float(np.mean([s["pareto"]["any_retained_probability"] for s in all_scores])),
                  "probability_all_retained": float(np.mean([s["pareto"]["all_retained_probability"] for s in all_scores]))}
        summary[policy] = {"shortlist_size": 2 if policy.endswith("top2") else 1,
                           "metrics": metrics, "temporal_classes": temporal, "pareto": pareto}
    return summary


def _run_folds(groups: list[dict], candidate_sets: list[tuple[int, ...]],
               training_seeds: list[int] | None = None,
               adjudication_seeds: list[int] | None = None) -> dict:
    folds = []
    for held in candidate_sets:
        train = [g for i, g in enumerate(groups) if i not in held]
        candidates = [groups[i] for i in held]
        train_view, cand_view = feature_view(train), feature_view(candidates)
        y_train = mean_labels(train, "language_bpb", training_seeds)
        decisions = {p: decide_static(train_view, y_train, cand_view, p) for p in POLICIES}
        # Every choice is frozen before this point; adjudication sees held labels.
        folds.append({"training_config_ids": [g["config_id"] for g in train],
                      "candidate_config_ids": [g["config_id"] for g in candidates],
                      "policies": {p: {"decision": decision,
                                       "adjudication": adjudicate(decision, candidates, adjudication_seeds)}
                                   for p, decision in decisions.items()}})
    return {"fold_count": len(folds), "folds_are_independent": False,
            "training_seed_ids": training_seeds or groups[0]["seeds"],
            "adjudication_seed_ids": adjudication_seeds or groups[0]["seeds"],
            "selection_target": "language_bpb_only", "summary": _summarize(folds), "folds": folds}


def own_target_reproduction(groups: list[dict]) -> dict:
    """Keep the original per-objective selector comparison distinct."""
    result = {}
    for metric in METRICS:
        y = mean_labels(groups, metric)
        if np.all(y == y[0]):
            result[metric] = {"status": "constant_target_no_discrimination", "constant_value": float(y[0]),
                              "mean_regret": None, "competence_inferred": False}
            continue
        direction = METRICS[metric][1]
        sign = 1 if direction == "minimize" else -1
        scores = {p: [] for p in ("ridge_top1", "random_top1", "smallest_top1")}
        for held in itertools.combinations(range(len(groups)), 3):
            train_indices = [i for i in range(len(groups)) if i not in held]
            train, candidates = [groups[i] for i in train_indices], [groups[i] for i in held]
            actual = {g["config_id"]: float(y[i]) for i, g in zip(held, candidates)}
            oracle = (min if sign == 1 else max)(actual.values())
            for policy in scores:
                decision = decide_static(feature_view(train), y[train_indices], feature_view(candidates), policy, direction)
                scores[policy].append(sum(s["probability"] * max(0.0, sign * (actual[s["ids"][0]] - oracle))
                                          for s in decision["shortlists"]))
        result[metric] = {"status": "retrospective_descriptive_only", "fold_count": len(scores["ridge_top1"]),
                          "selection_target": metric,
                          "mean_regret": {p: float(np.mean(v)) for p, v in scores.items()}}
    return result


def analyze_static(data: dict) -> dict:
    """Pure analysis API for synthetic tests; use run_static for historical data."""
    groups, inventory = prepare_data(data)
    triples = list(itertools.combinations(range(len(groups)), 3))
    main = _run_folds(groups, triples)
    lineage_sets = [tuple(i for i, g in enumerate(groups) if g["temporal_class"] == c)
                    for c in TEMPORAL_CLASSES]
    if any(len(held) < 2 or len(groups) - len(held) < 2 for held in lineage_sets):
        raise StaticProtocolError("lineage holdout requires each declared lineage with at least two candidates")
    lineage = _run_folds(groups, lineage_sets)
    lineage["interpretation"] = "Structural extrapolation within this campaign; only three correlated temporal-class blocks."
    for c, fold in zip(TEMPORAL_CLASSES, lineage["folds"]):
        fold["heldout_temporal_class"] = c
    seed_holdouts = {}
    for seed in groups[0]["seeds"]:
        other = [s for s in groups[0]["seeds"] if s != seed]
        block = _run_folds(groups, triples, other, [seed])
        # Full predictions and scores remain in main; retain every sensitivity
        # decision but omit repetitive per-fold diagnostic arithmetic here.
        block["decisions"] = [{"training_config_ids": f["training_config_ids"],
                               "candidate_config_ids": f["candidate_config_ids"],
                               "shortlists": {p: f["policies"][p]["decision"]["shortlists"] for p in POLICIES}}
                              for f in block.pop("folds")]
        block["interpretation"] = "Held seed excluded from all fitting labels and held configurations excluded from fitting; still retrospective."
        seed_holdouts[str(seed)] = block
    all_values = {g["config_id"]: {m: float(mean_labels([g], m)[0]) for m in VARIABLE_METRICS} for g in groups}
    zero_metrics = {m: bool(all(all(g["seed_labels"][s][m] == 0 for s in g["seeds"]) for g in groups))
                    for m in ("four_paired", "eight_paired", "revision")}
    qualified = [g["config_id"] for g in groups if all(
        g["seed_labels"][s][m] >= .9 for s in g["seeds"] for m in ("four_paired", "eight_paired", "revision"))]
    return {
        "schema": "cog-selection-002-static-v1", "inventory": inventory,
        "policy": {"ridge_alpha": RIDGE_ALPHA, "feature_names": list(FEATURES),
                   "feature_scaling": "training_configuration_mean_and_population_std_only",
                   "intercept": "unpenalized", "tie_tolerance": TIE_ATOL,
                   "tie_break": "lexicographic_id", "hyperparameters_tuned": False,
                   "diversity": "second ridge-ranked candidate from a different temporal class when available",
                   "policy_design_status": "retrospective_extension_after_endpoints_known"},
        "own_target_reproduction": own_target_reproduction(groups),
        "language_frozen_shortlists": main,
        "leave_temporal_class_out": lineage,
        "leave_seed_and_config_out": seed_holdouts,
        "global_development_pareto_ids": _pareto_ids(all_values),
        "configuration_mean_development_outcomes": all_values,
        "joint_memory_gate": {"required_each_seed": .9, "paired_metrics_all_zero": zero_metrics,
                              "memory_gate_pass_count": len(qualified), "configuration_count": len(groups),
                              "interpretation": "Memory gates are necessary but not sufficient; even a pass would not authorize promotion."},
        "resource_accounting": {"historical_acquisition_complete_cost": None,
                                "cost_status": "unknown_not_zero",
                                "paid_prefixes_for_static_policy": 0,
                                "selector_execution_cost": "measured by outer runner separately",
                                "historical_compute_saved": 0,
                                "nominal_new_finalist_configurations_per_pool": {
                                    p: (2 if p.endswith("top2") else 1) for p in POLICIES},
                                "nominal_new_fits_at_original_three_seed_replication": {
                                    p: 3 * (2 if p.endswith("top2") else 1) for p in POLICIES},
                                "original_all_three_candidate_replications_fit_count": 9},
        "limitations": [
            "220 overlapping pools are not 220 independent experiments; no fold-based significance claim is supported.",
            "Original mean-seed reproduction reuses the same seed identities across other configurations.",
            "The nested seed holdout removes those labels but remains one campaign with only three seeds.",
            "NN, SS and BB are temporal structures within COG, not independently sampled architecture families.",
            "Eight-long and reset are varying development diagnostics; neither proves paired-memory competence.",
            "Best-available memory regret describes shortlist coverage; language-finalist regret describes selecting by language alone.",
            "Shortlist outcomes do not establish adequate pretraining, prospective selection value or measured training savings.",
            "All historical sources are read-only; no model training or protected evaluation is performed.",
        ],
    }


def run_static(normalized_path: Path) -> dict:
    """Authenticated entry point used by the offline reproduction runner."""
    raw = Path(normalized_path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != PINNED_NORMALIZED_SHA256:
        raise StaticProtocolError("historical normalized evidence hash mismatch")
    result = analyze_static(json.loads(raw))
    result["source_sha256"] = digest
    result["pinned_commit"] = "58161d3d9fdbfabe6c8a61a1e0e831fff8a80ce0"
    return result
