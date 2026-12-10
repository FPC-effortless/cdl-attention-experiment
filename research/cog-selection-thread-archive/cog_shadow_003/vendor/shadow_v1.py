"""Offline shadow commitments and joint-language/memory adjudication.

This module cannot train, stop, resume or schedule a model. It validates declared
identities and event ordering; it cannot prove scientific adequacy, upstream
feature provenance or an externally trusted pre-training timestamp. The receipt
must be committed independently before revealing any candidate outcomes.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
import random


def _bytes(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"),
                       ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def digest(value) -> str:
    """SHA256 of the package's canonical UTF-8 JSON representation."""
    return hashlib.sha256(_bytes(value)).hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _hash(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _int(value, minimum=0):
    return type(value) is int and value >= minimum


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _time(value):
    _require(isinstance(value, str), "Missing declared event timestamp")
    try:
        result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("Malformed event timestamp") from exc
    _require(result.tzinfo is not None and result.utcoffset() is not None, "Timezone required")
    return result.astimezone(timezone.utc)


def validate_plan(plan) -> None:
    """Check a bound shadow contract, not the truth of its scientific declarations."""
    _require(isinstance(plan, dict), "Plan must be an object")
    _require(set(plan) == {"schema", "campaign_id", "execution_mode", "ridge_effect",
             "early_stop_enabled", "cancel_candidate_enabled", "reduce_training_allocation_enabled",
             "automatic_live_pruning_enable", "budget_credit_fraction", "training_started",
             "shortlist_size", "random_seed", "adequate_training_rationale", "split_role",
             "protected_test_accessed", "provenance", "candidates", "gates"},
             "Unexpected or missing plan fields; candidate outcomes are not plan inputs")
    _bytes(plan)  # Reject NaNs anywhere, even in metadata not used for selection.
    _require(plan.get("schema") == "cog-shadow-plan-v1", "Unsupported plan schema")
    _require(isinstance(plan.get("campaign_id"), str) and plan["campaign_id"].strip(), "Campaign required")
    _require(plan.get("execution_mode") == "shadow" and plan.get("ridge_effect") == "priority_only",
             "Only shadow, priority-only ridge is supported")
    for name in ("early_stop_enabled", "cancel_candidate_enabled", "reduce_training_allocation_enabled",
                 "automatic_live_pruning_enable", "training_started", "protected_test_accessed"):
        _require(plan.get(name) is False, f"{name} must be explicitly false")
    _require(_finite(plan.get("budget_credit_fraction")) and plan["budget_credit_fraction"] == 0,
             "Simulated savings receive zero budget credit")
    _require(plan.get("split_role") == "qualification_development", "Protected or missing split role")
    _require(isinstance(plan.get("adequate_training_rationale"), str)
             and plan["adequate_training_rationale"].strip(), "Adequate-training rationale required")
    prov = plan.get("provenance", {})
    _require(isinstance(prov, dict), "Provenance must be an object")
    provenance_keys = {"source_manifest_sha256", "data_manifest_sha256", "selector_manifest_sha256",
                       "gate_manifest_sha256", "coefficient_sha256", "scaler_sha256"}
    _require(set(prov) == provenance_keys, "Unexpected or missing provenance fields")
    for name in provenance_keys:
        _require(_hash(prov.get(name)), f"Unbound provenance: {name}")
    candidates = plan.get("candidates")
    _require(isinstance(candidates, list) and len(candidates) >= 3,
             "Primary top-two elimination assessment requires at least three candidates")
    ids = []
    for c in candidates:
        _require(isinstance(c, dict) and set(c) == {"config_id", "seeds", "required_exposure", "source_sha256", "recipe_sha256"},
                 "Candidate must contain declared identity, exposure and seeds only")
        _require(isinstance(c["config_id"], str) and c["config_id"].strip(), "Candidate ID required")
        ids.append(c["config_id"])
        seeds = c["seeds"]
        _require(isinstance(seeds, list) and seeds and all(_int(s) for s in seeds)
                 and len(set(seeds)) == len(seeds), "Distinct nonnegative integer seeds required")
        exposure = c["required_exposure"]
        _require(isinstance(exposure, dict) and set(exposure) == {"training_targets", "memory_examples"}
                 and _int(exposure["training_targets"], 1) and _int(exposure["memory_examples"]),
                 "Every arm requires declared complete training and memory exposure")
        _require(_hash(c["source_sha256"]) and _hash(c["recipe_sha256"]), "Unbound candidate source or recipe")
    _require(len(ids) == len(set(ids)), "Duplicate candidate ID")
    _require(type(plan.get("shortlist_size")) is int and plan["shortlist_size"] == 2,
             "This primary protocol freezes top-two shortlists")
    _require(_int(plan.get("random_seed")), "Random-control seed must be committed")
    gates = plan.get("gates")
    _require(isinstance(gates, list) and gates, "Language and memory gates required")
    metrics, kinds = [], set()
    for gate in gates:
        _require(isinstance(gate, dict) and set(gate) == {"metric", "kind", "direction", "threshold", "unit"}, "Malformed gate")
        _require(isinstance(gate["metric"], str) and gate["metric"].strip(), "Gate metric required")
        _require(gate["kind"] in ("language", "memory"), "Unknown gate kind")
        _require(gate["direction"] in ("minimize", "maximize") and _finite(gate["threshold"]), "Invalid gate")
        _require(isinstance(gate["unit"], str) and gate["unit"].strip(), "Gate unit required")
        if gate["unit"] == "fraction":
            _require(0 <= gate["threshold"] <= 1, "Fraction threshold outside [0,1]")
        if gate["unit"] == "bits_per_byte":
            _require(gate["threshold"] >= 0, "Bits-per-byte threshold must be nonnegative")
        metrics.append(gate["metric"])
        kinds.add(gate["kind"])
    _require(kinds == {"language", "memory"} and len(metrics) == len(set(metrics)),
             "Distinct conjunctive language and memory gates required")
    _require(prov["gate_manifest_sha256"] == digest(gates), "Gate manifest digest mismatch")


def _write_new(path, value):
    with Path(path).open("xb") as stream:
        stream.write(_bytes(value))
        stream.flush()
        os.fsync(stream.fileno())


def _implementation_hash():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def lock_decisions(plan, ridge_order: list[str], output_dir: Path) -> dict:
    """Seal candidate-ID choices in a new directory; no outcome object accepted."""
    validate_plan(plan)
    ids = sorted(c["config_id"] for c in plan["candidates"])
    _require(isinstance(ridge_order, list) and len(ridge_order) == len(ids)
             and all(isinstance(x, str) for x in ridge_order)
             and sorted(ridge_order) == ids, "Ridge order must rank every declared candidate exactly once")
    created = datetime.now(timezone.utc).isoformat()
    record = {"schema": "cog-shadow-decision-v1", "campaign_id": plan["campaign_id"],
              "created_at_utc": created, "plan_sha256": digest(plan),
              "implementation_sha256": _implementation_hash(),
              "execution_mode": "shadow", "budget_credit_fraction": 0.0,
              "required_endpoint_inventory": [{"config_id": c["config_id"], "seed": s}
                    for c in sorted(plan["candidates"], key=lambda c: c["config_id"]) for s in sorted(c["seeds"])],
              "policies": {"ridge": {"ranking": ridge_order.copy(), "selected": ridge_order[:2]},
                           "random": {"selected": random.Random(plan["random_seed"]).sample(ids, 2),
                                      "seed": plan["random_seed"], "distribution": "uniform_without_replacement"}}}
    receipt = {"schema": "cog-shadow-receipt-v1", "campaign_id": plan["campaign_id"],
               "created_at_utc": created, "plan_sha256": record["plan_sha256"],
               "implementation_sha256": record["implementation_sha256"],
               "decision_sha256": digest(record), "external_timestamp_attested": False}
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=False)
    _write_new(out / "decision.json", record)
    _write_new(out / "receipt.json", receipt)
    return receipt


def _read_commitment(plan, path, receipt):
    validate_plan(plan)
    _require(isinstance(receipt, dict), "Expected receipt must be an object")
    _require(receipt.get("schema") == "cog-shadow-receipt-v1", "Invalid expected receipt")
    raw = Path(path).read_bytes()
    _require(_hash(receipt.get("decision_sha256")) and hashlib.sha256(raw).hexdigest() == receipt["decision_sha256"],
             "Decision bytes disagree with independently retained receipt")
    record = json.loads(raw)
    _require(isinstance(record, dict), "Decision must be an object")
    for key, expected in (("campaign_id", plan["campaign_id"]), ("plan_sha256", digest(plan)),
                          ("implementation_sha256", _implementation_hash())):
        _require(record.get(key) == expected and receipt.get(key) == expected, f"Changed {key}")
    _require(record.get("created_at_utc") == receipt.get("created_at_utc"), "Commitment timestamp mismatch")
    _require(record.get("schema") == "cog-shadow-decision-v1", "Invalid decision schema")
    _require(record.get("execution_mode") == "shadow" and record.get("budget_credit_fraction") == 0.0,
             "Invalid committed operating authority")
    expected_inventory = [{"config_id": c["config_id"], "seed": s}
                          for c in sorted(plan["candidates"], key=lambda c: c["config_id"])
                          for s in sorted(c["seeds"])]
    _require(record.get("required_endpoint_inventory") == expected_inventory, "Committed cohort changed")
    ids = sorted(c["config_id"] for c in plan["candidates"])
    ranking = record["policies"]["ridge"]["ranking"]
    _require(sorted(ranking) == ids and len(ranking) == len(ids), "Invalid committed ranking")
    _require(record["policies"]["ridge"]["selected"] == ranking[:2], "Invalid ridge shortlist")
    expected_random = random.Random(plan["random_seed"]).sample(ids, 2)
    _require(record["policies"]["random"]["selected"] == expected_random, "Invalid random shortlist")
    return record


def adjudicate(plan, decision_path: Path, receipt: dict, endpoints: list[dict]) -> dict:
    """Score only after verifying the sealed choices and the complete cohort."""
    decision = _read_commitment(plan, decision_path, receipt)
    _bytes(endpoints)
    _require(isinstance(endpoints, list), "Endpoint inventory must be a list")
    candidates = {c["config_id"]: c for c in plan["candidates"]}
    expected = {(cid, s) for cid, c in candidates.items() for s in c["seeds"]}
    allowed = {"config_id", "seed", "status", "role", "protected", "source_sha256", "recipe_sha256", "data_manifest_sha256",
               "training_targets", "memory_examples", "metrics", "training_started_at_utc", "recorded_at_utc"}
    metric_gates = {g["metric"]: g for g in plan["gates"]}
    seen, passed, incomplete = set(), {}, []
    for row in endpoints:
        _require(isinstance(row, dict) and set(row) <= allowed, "Unexpected endpoint fields")
        _require(isinstance(row.get("config_id"), str), "Endpoint candidate ID required")
        identity = (row.get("config_id"), row.get("seed"))
        _require(type(row.get("seed")) is int and identity in expected and identity not in seen,
                 "Unexpected or duplicate candidate/seed endpoint")
        seen.add(identity)
        _require(row.get("role") == "qualification_development" and row.get("protected") is False,
                 "Protected or unspecified endpoint role")
        candidate = candidates[identity[0]]
        _require(row.get("source_sha256") == candidate["source_sha256"]
                 and row.get("recipe_sha256") == candidate["recipe_sha256"], "Endpoint source/recipe drift")
        _require(row.get("data_manifest_sha256") == plan["provenance"]["data_manifest_sha256"],
                 "Endpoint data manifest missing or changed")
        _require(row.get("status") in ("complete", "failed", "incomplete"), "Unknown endpoint status")
        if row["status"] != "complete":
            incomplete.append({"config_id": identity[0], "seed": identity[1], "reason": row["status"]})
            continue
        starts, recorded = _time(row.get("training_started_at_utc")), _time(row.get("recorded_at_utc"))
        _require(starts >= _time(decision["created_at_utc"]) and recorded >= starts,
                 "Declared candidate training precedes commitment or endpoint precedes training")
        for field in ("training_targets", "memory_examples"):
            _require(_int(row.get(field)), f"Missing or invalid measured exposure: {field}")
        metrics = row.get("metrics")
        _require(isinstance(metrics, dict) and set(metrics) == set(metric_gates)
                 and all(_finite(v) for v in metrics.values()), "Incomplete or invalid gate metrics")
        for metric, value in metrics.items():
            if metric_gates[metric]["unit"] == "fraction":
                _require(0 <= value <= 1, "Fraction endpoint outside [0,1]")
            if metric_gates[metric]["unit"] == "bits_per_byte":
                _require(value >= 0, "Bits-per-byte endpoint must be nonnegative")
        if any(row[k] < v for k, v in candidate["required_exposure"].items()):
            incomplete.append({"config_id": identity[0], "seed": identity[1], "reason": "underbudget"})
            continue
        passed[identity] = all(metrics[g["metric"]] <= g["threshold"] if g["direction"] == "minimize"
                               else metrics[g["metric"]] >= g["threshold"] for g in plan["gates"])
    incomplete.extend({"config_id": cid, "seed": seed, "reason": "missing"} for cid, seed in sorted(expected - seen))
    qualified = None if incomplete else sorted(cid for cid, c in candidates.items() if all(passed[(cid, s)] for s in c["seeds"]))
    status = "incomplete" if incomplete else "complete" if qualified else "uninformative_for_competent_model_elimination"
    policies = {}
    for name in ("ridge", "random"):
        chosen = decision["policies"][name]["selected"]
        excluded = None if qualified is None else sorted(set(qualified) - set(chosen))
        retained = None if qualified is None else sorted(set(qualified) & set(chosen))
        policies[name] = {"selected_config_ids": chosen, "excluded_qualified_config_ids": excluded,
                          "retained_qualified_config_ids": retained,
                          "excludes_any_qualified": bool(excluded) if qualified else None,
                          "lost_all_qualified": not bool(retained) if qualified else None,
                          "qualified_miss_rate": len(excluded) / len(qualified) if qualified else None}
    return {"schema": "cog-shadow-adjudication-v1", "campaign_id": plan["campaign_id"], "status": status,
            "execution_mode": "shadow", "decision_sha256": receipt["decision_sha256"],
            "joint_qualified_config_ids": qualified, "joint_qualified_count": None if qualified is None else len(qualified),
            "incomplete_endpoints": incomplete, "policies": policies,
            "budget_credit_fraction": 0.0, "realized_savings_fraction": None,
            "automatic_live_pruning_enable": False, "external_timestamp_attested": False,
            "claims_limit": "Declared identities/event order checked; scientific adequacy, upstream provenance and external commitment are not attested"}
