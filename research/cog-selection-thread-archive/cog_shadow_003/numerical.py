"""Offline numerical-receipt admission. No model, accelerator, or scheduler API.

The trusted contract and its complete inventory must be reviewed independently.
Authenticating supplied bytes does not establish that their declarations are true.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math


GATE_ID = "cog-structure-003-native-original-v1"
SCOPES = {"original_native_numerical_gate_only": GATE_ID,
          "per_candidate_runtime_gate": "cog-future-candidate-runtime-fp32-v1"}
TOLERANCES = {"ordinary": (1e-5, 1e-3), "parameter_delta": (1e-7, 5e-3),
              "exact": (0.0, 0.0), "argmax": (0.0, 0.0)}
MINIMUM_COVERAGE = {
    "update1": {"ordinary", "parameter_delta", "argmax"},
    "update2": {"ordinary", "parameter_delta", "argmax"},
    "resume": {"exact"}, "carry": {"ordinary"}, "decode": {"ordinary", "argmax"},
}
IDENTITY_KEYS = ("source_sha256", "data_manifest_sha256", "recipe_sha256", "device", "precision", "gate_id", "scope", "config_id")


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n"


def sha256(raw):
    return hashlib.sha256(raw.encode("utf-8") if isinstance(raw, str) else raw).hexdigest()


def _hash(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _object(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, "duplicate_json_key:" + key)
        result[key] = value
    return result


def _parse(raw):
    def bad_constant(value):
        raise ValueError("nonfinite_json_constant:" + value)
    result = json.loads(raw, object_pairs_hook=_object, parse_constant=bad_constant)
    def visit(value):
        if isinstance(value, dict):
            for x in value.values():
                visit(x)
        elif isinstance(value, list):
            for x in value:
                visit(x)
        elif isinstance(value, float):
            _require(math.isfinite(value), "nonfinite_json_number")
    visit(result)
    return result


def _validate_contract(contract):
    _require(isinstance(contract, dict) and set(contract) == {
        "schema", "source_sha256", "data_manifest_sha256", "recipe_sha256", "device", "precision",
        "gate_id", "scope", "config_id", "expected_receipt_sha256", "expected_checks"}, "malformed_contract")
    _require(contract["schema"] == "cog-numerical-contract-v1", "unsupported_contract_schema")
    for key in ("source_sha256", "data_manifest_sha256", "recipe_sha256", "expected_receipt_sha256"):
        _require(_hash(contract[key]), "unbound_contract_identity:" + key)
    _require(contract["scope"] in SCOPES and contract["gate_id"] == SCOPES[contract["scope"]], "wrong_gate_scope")
    _require(isinstance(contract["config_id"], str) and contract["config_id"].strip(), "candidate_identity_required")
    if contract["scope"] == "original_native_numerical_gate_only":
        _require(contract["config_id"] == "native", "original_native_scope_cannot_be_reassigned")
    _require(contract["device"] == "Tesla T4" and contract["precision"] == "float32", "wrong_original_device_or_precision")
    inventory = contract["expected_checks"]
    _require(isinstance(inventory, list) and inventory, "missing_expected_inventory")
    names, coverage = set(), {phase: set() for phase in MINIMUM_COVERAGE}
    for row in inventory:
        _require(isinstance(row, dict) and set(row) == {"name", "phase", "kind", "count"}, "malformed_expected_check")
        name, phase, kind = row["name"], row["phase"], row["kind"]
        _require(isinstance(name, str) and name and name not in names, "duplicate_or_invalid_expected_check")
        _require(isinstance(phase, str) and phase.strip() and kind in TOLERANCES, "unknown_check_phase_or_kind")
        if contract["scope"] == "original_native_numerical_gate_only":
            _require(phase in MINIMUM_COVERAGE, "unknown_original_gate_phase")
        _require(type(row["count"]) is int and row["count"] > 0, "invalid_expected_value_count")
        names.add(name)
        coverage.setdefault(phase, set()).add(kind)
    _require(all(required <= coverage[phase] for phase, required in MINIMUM_COVERAGE.items()),
             "expected_inventory_lacks_required_phases")
    return {row["name"]: row for row in inventory}


def assess_numerics(contract, receipt):
    """Return a mechanical assessment of exact raw JSON, never training authority.

    receipt is None or {"raw_json": <exact UTF-8 JSON text>}. The independent
    artifact receipt supplies contract.expected_receipt_sha256. It is not a hash
    predicted before execution. Contract identities/inventory are frozen earlier.
    """
    result = {"schema": "cog-numerical-assessment-v1", "status": "not_run",
              "qualification_passed": False, "blockers": [], "diagnostic_complete": None,
              "gate_executed": False, "complete_inventory": False, "expected_checks": None,
              "observed_checks": None, "failed_checks": [], "declared_evidence_class": None,
              "admission_scope": None, "config_id": None, "full_training_admitted": False}
    if receipt is None:
        result["blockers"] = ["missing_original_gate_receipt"]
        return result
    try:
        inventory = _validate_contract(contract)
        result["admission_scope"] = contract["scope"]
        result["config_id"] = contract["config_id"]
        result["expected_checks"] = len(inventory)
        _require(isinstance(receipt, dict) and set(receipt) == {"raw_json"}
                 and isinstance(receipt["raw_json"], str), "exact_raw_json_required")
        raw = receipt["raw_json"]
        _require(sha256(raw) == contract["expected_receipt_sha256"], "raw_receipt_digest_mismatch")
        data = _parse(raw)
        _require(isinstance(data, dict) and set(data) == {
            "schema", *IDENTITY_KEYS, "diagnostic_complete", "gate_execution", "process_returncode",
            "checks", "evidence_class"}, "malformed_receipt_or_summary_only")
        _require(data["schema"] == "cog-normalized-numerical-receipt-v1", "unsupported_receipt_schema")
        for key in IDENTITY_KEYS:
            _require(data[key] == contract[key], "receipt_identity_mismatch:" + key)
        _require(type(data["diagnostic_complete"]) is bool, "invalid_diagnostic_completion_flag")
        _require(data["evidence_class"] in ("synthetic_fixture", "declared_model_gate_evidence"), "missing_evidence_class")
        result["diagnostic_complete"] = data["diagnostic_complete"]
        result["declared_evidence_class"] = data["evidence_class"]
        execution = data["gate_execution"]
        _require(execution in ("not_run", "completed", "failed_to_complete"), "unknown_gate_execution_state")
        _require(isinstance(data["checks"], list), "comparison_inventory_required")
        result["observed_checks"] = len(data["checks"])
        if execution == "not_run":
            _require(data["process_returncode"] is None and not data["checks"], "not_run_receipt_has_gate_results")
            result["blockers"] = ["original_gate_not_run"]
            return result
        result["gate_executed"] = True
        _require(type(data["process_returncode"]) is int, "integer_process_returncode_required")
        seen = set()
        for row in data["checks"]:
            _require(isinstance(row, dict) and set(row) == {
                "name", "phase", "kind", "atol", "rtol", "reference", "candidate", "original_backend_passed"}, "malformed_comparison")
            name = row["name"]
            _require(isinstance(name, str) and name in inventory and name not in seen, "unexpected_or_duplicate_check")
            expected = inventory[name]
            _require(row["phase"] == expected["phase"] and row["kind"] == expected["kind"], "comparison_role_mismatch:" + name)
            tolerance = TOLERANCES[row["kind"]]
            _require(_finite(row["atol"]) and _finite(row["rtol"])
                     and (row["atol"], row["rtol"]) == tolerance, "changed_original_tolerance:" + name)
            _require(type(row["original_backend_passed"]) is bool, "original_backend_comparison_verdict_required:" + name)
            ref, candidate = row["reference"], row["candidate"]
            _require(isinstance(ref, list) and isinstance(candidate, list)
                     and len(ref) == len(candidate) == expected["count"], "comparison_value_count_mismatch:" + name)
            _require(all(_finite(x) for x in ref + candidate), "nonfinite_or_nonnumeric_comparison:" + name)
            if row["kind"] == "argmax":
                _require(all(type(x) is int and 0 <= x < 256 for x in ref + candidate), "invalid_byte_prediction:" + name)
            failures = 0
            for a, b in zip(ref, candidate):
                error, bound = abs(b - a), tolerance[0] + tolerance[1] * abs(a)
                _require(math.isfinite(error) and math.isfinite(bound), "comparison_arithmetic_overflow:" + name)
                failures += error > bound
            if failures or not row["original_backend_passed"]:
                result["failed_checks"].append({"name": name, "failed_values": failures, "values": len(ref),
                                                "original_backend_passed": row["original_backend_passed"]})
            seen.add(name)
        missing = sorted(set(inventory) - seen)
        result["complete_inventory"] = not missing
        if missing or execution == "failed_to_complete":
            result["status"] = "incomplete"
            result["blockers"] = (["missing_comparisons:" + ",".join(missing)] if missing else [])
            if execution == "failed_to_complete":
                result["blockers"].append("gate_failed_to_complete")
        elif result["failed_checks"] or data["process_returncode"] != 0:
            result["status"] = "failed"
            if result["failed_checks"]:
                result["blockers"].append("original_numerical_comparisons_failed")
            if data["process_returncode"] != 0:
                result["blockers"].append("nonzero_gate_process_exit")
        else:
            result["status"] = "passed"
            result["qualification_passed"] = True
        return result
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        result["status"] = "invalid"
        result["qualification_passed"] = False
        result["blockers"].append(str(exc))
        return result


def synthetic_fixture(scope="original_native_numerical_gate_only", config_id=None):
    """Return an explicitly synthetic passing contract/receipt, never model data."""
    _require(scope in SCOPES, "unknown_fixture_scope")
    config_id = config_id if config_id is not None else ("native" if scope == "original_native_numerical_gate_only" else "synthetic_candidate")
    inventory = []
    for phase in ("update1", "update2"):
        for label, kind in (("logits", "ordinary"), ("state", "ordinary"), ("gradients", "ordinary"),
                            ("parameter_delta", "parameter_delta"), ("argmax", "argmax")):
            inventory.append({"name": phase + "." + label, "phase": phase, "kind": kind, "count": 2})
    for name, phase, kind in (("resume.weights", "resume", "exact"), ("resume.optimizer", "resume", "exact"),
                              ("carry.state", "carry", "ordinary"), ("decode.logits", "decode", "ordinary"),
                              ("decode.argmax", "decode", "argmax")):
        inventory.append({"name": name, "phase": phase, "kind": kind, "count": 2})
    if scope == "per_candidate_runtime_gate":
        inventory.extend([{"name": "cache.consistency", "phase": "cache", "kind": "ordinary", "count": 2},
                          {"name": "causality.future_input", "phase": "causality", "kind": "exact", "count": 2}])
    contract = {"schema": "cog-numerical-contract-v1", "gate_id": SCOPES[scope], "scope": scope, "config_id": config_id,
                "source_sha256": sha256("SYNTHETIC SOURCE"), "data_manifest_sha256": sha256("SYNTHETIC DATA"),
                "recipe_sha256": sha256("SYNTHETIC RECIPE"), "device": "Tesla T4", "precision": "float32",
                "expected_checks": inventory, "expected_receipt_sha256": "0" * 64}
    data = {"schema": "cog-normalized-numerical-receipt-v1", **{k: contract[k] for k in IDENTITY_KEYS},
            "diagnostic_complete": True, "gate_execution": "completed", "process_returncode": 0,
            "checks": [], "evidence_class": "synthetic_fixture"}
    for expected in inventory:
        values = [1, 2] if expected["kind"] == "argmax" else [0.25, -0.5]
        data["checks"].append({k: expected[k] for k in ("name", "phase", "kind")})
        data["checks"][-1].update(atol=TOLERANCES[expected["kind"]][0], rtol=TOLERANCES[expected["kind"]][1],
                                  reference=values, candidate=deepcopy(values), original_backend_passed=True)
    receipt = {"raw_json": canonical_json(data)}
    contract["expected_receipt_sha256"] = sha256(receipt["raw_json"])
    return contract, receipt


def summarize_current_evidence(handoff_raw, original_raw, handoff_sha256, original_sha256):
    """Authenticate current status inputs; retain old failures separately.

    This does not translate aggregate historical errors into paired comparisons.
    It cannot promote a new gate without that gate's complete raw evidence.
    """
    _require(sha256(handoff_raw) == handoff_sha256, "handoff_digest_mismatch")
    _require(sha256(original_raw) == original_sha256, "original_digest_mismatch")
    handoff, original = _parse(handoff_raw), _parse(original_raw)
    _require(handoff.get("schema") == "cog-structure-004-review-handoff-v1", "unexpected_handoff_schema")
    _require(type(handoff.get("new_gpu_runs")) is int and handoff["new_gpu_runs"] >= 0, "missing_new_gpu_count")
    arms = original.get("arms")
    _require(isinstance(arms, dict) and arms, "missing_original_arms")
    total_checks = total_failures = 0
    for arm in arms.values():
        _require(type(arm.get("checks")) is int and arm["checks"] > 0, "invalid_original_check_count")
        total_checks += arm["checks"]
        counts = arm.get("failed_by_category")
        _require(isinstance(counts, dict) and all(type(v) is int and v >= 0 for v in counts.values()), "invalid_original_failure_counts")
        total_failures += sum(counts.values())
    _require(handoff.get("original_comparison_records") == total_checks, "historical_inventory_disagreement")
    no_new_run = handoff["new_gpu_runs"] == 0
    if no_new_run:
        _require(handoff.get("execution_correction_qualified") is False, "contradictory_handoff_qualification")
    return {"schema": "cog-current-numerical-status-v1", "new_original_gate_status": "not_run" if no_new_run else "receipt_required",
            "new_qualification_passed": False, "new_gpu_runs_reported": handoff["new_gpu_runs"],
            "historical_evidence": {"scope": original.get("scope"), "source_commit": original.get("source_commit"),
                "arm_statuses": {name: arm.get("status") for name, arm in arms.items()},
                "comparison_records": total_checks, "failed_assertions": total_failures, "raw_summary_sha256": original_sha256},
            "current_handoff_sha256": handoff_sha256, "full_training_admitted": False,
            "claims_limit": "Authenticated status records only; no new gate output supplied or executed"}
