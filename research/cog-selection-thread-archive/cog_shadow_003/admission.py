"""Combine offline evidence checks before sealing a shadow decision.

No function authorizes or launches training. A successful result means the
declared package is mechanically ready to seal; scientific review, source
inspection and independent external commitment remain separate responsibilities.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from selector import digest, rank_candidates
from resources import assess_resources
from numerical import assess_numerics
from vendor.shadow_v1 import adjudicate, lock_decisions, validate_plan


QUALITY_KEYS = {
    "schema", "campaign_id", "plan_sha256", "review_status", "target_unit",
    "adequacy_basis", "exposure_manifest_sha256", "curve_extension_plan_sha256",
    "feature_review_sha256", "candidate_manifest_sha256", "metric_definitions_sha256",
    "threshold_basis_sha256", "gate_roles", "data_isolation_receipt_sha256",
    "numerical_coverage", "independent_commitment_method", "independent_commitment_destination",
}
ROLES = {"language", "paired_retrieval", "revision", "unrelated_preservation"}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _component_hashes():
    root = Path(__file__).parent
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in ("admission.py", "selector.py", "numerical.py", "resources.py", "vendor/shadow_v1.py")}


def exact_random_reference(candidate_count, qualified_count):
    """Post-outcome reference over every uniform size-two subset of one cohort.

    These overlapping subsets are not independent experiments or confidence
    intervals. The precommitted single random shortlist remains the primary
    randomized control. No qualifying models means no safety denominator.
    """
    _require(type(candidate_count) is int and candidate_count >= 3, "At least three candidates required")
    _require(qualified_count is None or (type(qualified_count) is int and 0 <= qualified_count <= candidate_count),
             "Invalid qualifying count")
    result = {"candidate_count": candidate_count, "shortlist_size": 2, "qualified_count": qualified_count,
              "subset_count": math.comb(candidate_count, 2), "independent_experiment_count": 1,
              "is_confidence_interval": False, "descriptive_conditioned_on_complete_cohort": True,
              "probability_excludes_any_qualified": None, "probability_loses_all_qualified": None,
              "expected_qualified_retained": None, "expected_qualified_miss_rate": None}
    if not qualified_count:
        result["status"] = "incomplete" if qualified_count is None else "uninformative_no_qualifier"
        return result
    n, q, k = candidate_count, qualified_count, 2
    denominator = math.comb(n, k)
    retain_all = math.comb(n - q, k - q) / denominator if q <= k else 0.0
    result.update(status="exact_conditional_reference",
                  probability_excludes_any_qualified=1.0 - retain_all,
                  probability_loses_all_qualified=math.comb(n - q, k) / denominator if n - q >= k else 0.0,
                  expected_qualified_retained=q * k / n,
                  expected_qualified_miss_rate=1.0 - k / n)
    return result


def _exposure_inventory(plan):
    return [{"config_id": c["config_id"], "seeds": sorted(c["seeds"]),
             "required_exposure": c["required_exposure"]}
            for c in sorted(plan["candidates"], key=lambda x: x["config_id"])]


def assess_quality(plan, descriptors, review, contracts):
    """Validate frozen review bindings; do not infer adequacy from token ratios."""
    validate_plan(plan)
    _require(isinstance(review, dict) and set(review) == QUALITY_KEYS,
             "Missing or unexpected scientific-review fields")
    _require(review["schema"] == "cog-shadow-quality-review-v1", "Unsupported quality-review schema")
    _require(review["campaign_id"] == plan["campaign_id"] and review["plan_sha256"] == digest(plan),
             "Scientific review is bound to a different plan")
    _require(review["review_status"] in ("pending", "reviewed"), "Invalid scientific-review status")
    blockers = []
    if review["review_status"] != "reviewed":
        blockers.append("scientific_review_pending")
    _require(review["target_unit"] in ("utf8_byte_targets", "subword_targets"),
             "Training target units must be explicit; bytes and tokens are not interchangeable")
    _require(isinstance(review["adequacy_basis"], str) and review["adequacy_basis"].strip(),
             "Adequate-training basis is required")
    for key in ("curve_extension_plan_sha256", "feature_review_sha256", "metric_definitions_sha256",
                "threshold_basis_sha256", "data_isolation_receipt_sha256"):
        _require(_sha(review[key]), f"Unbound review evidence: {key}")
    _require(review["exposure_manifest_sha256"] == digest(_exposure_inventory(plan)),
             "Exposure or seed inventory changed after review")
    _require(review["candidate_manifest_sha256"] == digest(sorted(descriptors, key=lambda c: c["config_id"])),
             "Candidate descriptor inventory changed after feature review")
    common_seeds = sorted(plan["candidates"][0]["seeds"])
    _require(len(common_seeds) >= 3 and all(sorted(c["seeds"]) == common_seeds for c in plan["candidates"]),
             "This primary comparison requires at least three paired seeds for every candidate")
    roles = review["gate_roles"]
    _require(isinstance(roles, dict) and set(roles) == ROLES,
             "Language, paired retrieval, revision and preservation definitions are required")
    gates = {g["metric"]: g for g in plan["gates"]}
    used = []
    for role, names in roles.items():
        _require(isinstance(names, list) and names and all(isinstance(n, str) for n in names),
                 "Each required competence role needs named metrics")
        for name in names:
            _require(name in gates, "Review references a metric missing from the frozen plan")
            _require(gates[name]["kind"] == ("language" if role == "language" else "memory"),
                     "Metric kind disagrees with competence role")
            used.append(name)
    _require(len(used) == len(set(used)) and set(used) == set(gates),
             "Every competence gate must be assigned exactly once")
    for key in ("independent_commitment_method", "independent_commitment_destination"):
        _require(isinstance(review[key], str) and review[key].strip(), "Independent commitment destination is unbound")
    coverage = review["numerical_coverage"]
    _require(isinstance(coverage, list), "Numerical coverage review must be an inventory")
    by_id = {c["config_id"]: c for c in plan["candidates"]}
    seen = set()
    for row in coverage:
        _require(isinstance(row, dict) and set(row) == {"config_id", "training_recipe_sha256",
                 "numerical_contract_sha256", "coverage_review_sha256", "intended_precision_context_covered"},
                 "Invalid numerical coverage review")
        cid = row["config_id"]
        _require(cid in by_id and cid not in seen, "Duplicate or unknown numerical coverage candidate")
        seen.add(cid)
        _require(row["training_recipe_sha256"] == by_id[cid]["recipe_sha256"],
                 "Coverage review does not bind the intended training recipe")
        _require(cid in contracts and row["numerical_contract_sha256"] == digest(contracts[cid]),
                 "Coverage review does not bind the numerical contract")
        _require(_sha(row["coverage_review_sha256"]), "Coverage review evidence missing")
        if row["intended_precision_context_covered"] is not True:
            blockers.append(f"intended_runtime_coverage_pending:{cid}")
    if seen != set(by_id):
        blockers.append("incomplete_numerical_coverage_review")
    return {"status": "reviewed_declarations_bound" if not blockers else "pending",
            "ready": not blockers, "blockers": blockers, "review_sha256": digest(review),
            "scientific_adequacy_independently_established_by_code": False,
            "external_timestamp_attested": False}


def assess_readiness(plan, descriptors, artifact, normalized_path, ledger, review,
                     numerical_contracts, numerical_receipts, *, synthetic_fixture_mode=False):
    """Return a conjunction of mechanical checks, with no launch authority."""
    validate_plan(plan)
    ids = {c["config_id"] for c in plan["candidates"]}
    _require(isinstance(descriptors, list) and len(descriptors) == len(ids)
             and {c.get("config_id") for c in descriptors} == ids,
             "Selector and training cohorts must be identical")
    _require(isinstance(numerical_contracts, dict) and set(numerical_contracts) == ids,
             "Every candidate needs its own expected numerical contract")
    _require(isinstance(numerical_receipts, dict) and set(numerical_receipts) <= ids,
             "Unexpected numerical receipt candidate")
    _require(type(synthetic_fixture_mode) is bool, "Synthetic fixture mode must be explicit")
    if synthetic_fixture_mode:
        _require(plan["campaign_id"].startswith("SYNTHETIC-"), "Fixture mode requires a conspicuously synthetic campaign ID")
    selection = rank_candidates(artifact, descriptors, normalized_path)
    for key in ("selector_manifest_sha256", "coefficient_sha256", "scaler_sha256"):
        _require(plan["provenance"][key] == selection["provenance"][key],
                 f"Plan {key} differs from authenticated historical ridge")
    blockers = []
    if selection["ranking"] is None:
        blockers.append("ridge_abstained_out_of_domain")
    quality = assess_quality(plan, descriptors, review, numerical_contracts)
    blockers.extend(quality["blockers"])
    inventory = [(c["config_id"], seed) for c in plan["candidates"] for seed in c["seeds"]]
    _require(ledger["campaign_id"] == plan["campaign_id"], "Resource reservation is bound to a different campaign")
    resources = assess_resources(ledger, expected_inventory=inventory)
    if not resources["reservation_ready"]:
        blockers.append("full_all_arm_resource_reservation_incomplete")
    if not resources["adequacy_declared_reviewed"]:
        blockers.append("resource_adequacy_review_pending")
    requirements = {c["config_id"]: c["required_exposure"] for c in plan["candidates"]}
    for fit in resources["per_fit"]:
        required = requirements.get(fit["config_id"])
        if (required is None or fit["required_training_targets"] != required["training_targets"]
                or fit["required_memory_examples"] != required["memory_examples"]
                or fit["exposure_unit"] != review["target_unit"]):
            blockers.append(f"resource_exposure_binding_mismatch:{fit['fit_id']}")
    numerical = {}
    for candidate in plan["candidates"]:
        cid = candidate["config_id"]
        contract = numerical_contracts[cid]
        _require(contract["source_sha256"] == candidate["source_sha256"], "Numerical source does not match candidate")
        _require(contract["data_manifest_sha256"] == plan["provenance"]["data_manifest_sha256"],
                 "Numerical data manifest does not match the reviewed qualification data")
        numerical[cid] = assess_numerics(contract, numerical_receipts.get(cid))
        if (numerical[cid].get("admission_scope") != "per_candidate_runtime_gate"
                or contract.get("config_id") != cid):
            blockers.append(f"numerical_scope_does_not_cover_candidate:{cid}")
        if not numerical[cid]["qualification_passed"]:
            blockers.append(f"numerical_qualification_unresolved:{cid}")
    synthetic_flags = [resources["synthetic_only"]] + [
        item.get("declared_evidence_class") == "synthetic_fixture" for item in numerical.values()]
    synthetic = any(synthetic_flags)
    if synthetic and not synthetic_fixture_mode:
        blockers.append("synthetic_evidence_cannot_bind_real_campaign")
    if synthetic_fixture_mode and not all(synthetic_flags):
        blockers.append("fixture_mode_requires_only_synthetic_evidence")
    return {"schema": "cog-shadow-readiness-v1", "campaign_id": plan["campaign_id"],
            "ready_to_seal": not blockers, "blockers": blockers,
            "synthetic_fixture_mode": synthetic_fixture_mode, "contains_synthetic_evidence": synthetic,
            "selection": selection, "quality": quality, "resources": resources, "numerical": numerical,
            "launch_authorized": False, "automatic_live_pruning_enable": False,
            "budget_credit_fraction": 0.0, "realized_savings_fraction": None,
            "external_timestamp_attested": False,
            "claims_limit": "Mechanical consistency of supplied records; not independent scientific review or execution authorization"}


def lock_reviewed_shadow(plan, descriptors, artifact, normalized_path, ledger, review,
                         numerical_contracts, numerical_receipts, output_dir, *, synthetic_fixture_mode=False):
    """Seal only an authenticated, compatible ranking with all prerequisite records."""
    result = assess_readiness(plan, descriptors, artifact, normalized_path, ledger, review,
                              numerical_contracts, numerical_receipts, synthetic_fixture_mode=synthetic_fixture_mode)
    _require(result["ready_to_seal"], "Shadow package is not ready to seal: " + "; ".join(result["blockers"]))
    # One decision prevents a separate supplied ranking from bypassing the adapter.
    receipt = lock_decisions(plan, result["selection"]["ranking"], Path(output_dir))
    audit = {"schema": "cog-shadow-integration-receipt-v1", "shadow_receipt": receipt,
             "readiness_sha256": digest(result), "selection_sha256": result["selection"]["decision_sha256"],
             "quality_review_sha256": digest(review), "resource_ledger_sha256": digest(ledger),
             "numerical_contracts_sha256": digest(numerical_contracts),
             "component_sha256": _component_hashes(),
             "synthetic_fixture_mode": synthetic_fixture_mode,
             "launch_authorized": False, "external_timestamp_attested": False,
             "budget_credit_fraction": 0.0, "realized_savings_fraction": None}
    for name, obj in (("readiness.json", result), ("integration_receipt.json", audit)):
        with (Path(output_dir) / name).open("x", encoding="utf-8") as stream:
            json.dump(obj, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
    return audit


def adjudicate_reviewed_shadow(plan, descriptors, artifact, normalized_path, ledger, review,
                               numerical_contracts, numerical_receipts, output_dir,
                               expected_integration_receipt, endpoints):
    """Verify the independently retained integration receipt before scoring outcomes.

    ``ledger`` here is the original reservation, not a changed measured ledger.
    Actual resource reconciliation is a separate post-run report; it cannot
    rewrite the commitment or authorize a savings claim from a shadow run.
    """
    audit = expected_integration_receipt
    _require(isinstance(audit, dict) and audit.get("schema") == "cog-shadow-integration-receipt-v1",
             "Expected independently retained integration receipt required")
    _require(audit.get("component_sha256") == _component_hashes(), "Committed integration implementation changed")
    result = assess_readiness(plan, descriptors, artifact, normalized_path, ledger, review,
                              numerical_contracts, numerical_receipts,
                              synthetic_fixture_mode=audit.get("synthetic_fixture_mode"))
    _require(result["ready_to_seal"] and digest(result) == audit.get("readiness_sha256"),
             "Pre-outcome readiness records changed after commitment")
    for field, value in (("quality_review_sha256", digest(review)), ("resource_ledger_sha256", digest(ledger)),
                         ("numerical_contracts_sha256", digest(numerical_contracts)),
                         ("selection_sha256", result["selection"]["decision_sha256"])):
        _require(audit.get(field) == value, "Committed integration binding changed: " + field)
    directory = Path(output_dir)
    stored_readiness = json.loads((directory / "readiness.json").read_text(encoding="utf-8"))
    _require(digest(stored_readiness) == audit["readiness_sha256"], "Stored readiness sidecar changed")
    stored_shadow_receipt = json.loads((directory / "receipt.json").read_text(encoding="utf-8"))
    _require(digest(stored_shadow_receipt) == digest(audit["shadow_receipt"]), "Stored shadow receipt copy changed")
    recorded = json.loads((directory / "integration_receipt.json").read_text(encoding="utf-8"))
    _require(digest(recorded) == digest(audit), "Stored receipt differs from independently retained integration receipt")
    outcome = adjudicate(plan, directory / "decision.json", audit["shadow_receipt"], endpoints)
    outcome["integration_receipt_sha256"] = digest(audit)
    outcome["synthetic_fixture_mode"] = audit["synthetic_fixture_mode"]
    outcome["exact_uniform_random_reference"] = exact_random_reference(len(plan["candidates"]),
                                                                       outcome["joint_qualified_count"])
    return outcome
