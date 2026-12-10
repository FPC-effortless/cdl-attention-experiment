"""Synthetic integration inputs only; no real campaign budget or model results."""
from __future__ import annotations

import json
from pathlib import Path

from numerical import canonical_json, sha256, synthetic_fixture as numerical_fixture
from resources import synthetic_fixture as resource_fixture
from selector import build_artifact, digest, rank_candidates


NORMALIZED = Path(__file__).parent / "selector_fixtures" / "normalized.json"


def rebind_review(bundle):
    """Test helper: deliberately rebind declarations after explicit test mutations."""
    plan = bundle["plan"]
    review = bundle["review"]
    review["plan_sha256"] = digest(plan)
    review["candidate_manifest_sha256"] = digest(sorted(bundle["descriptors"], key=lambda x: x["config_id"]))
    review["exposure_manifest_sha256"] = digest([
        {"config_id": c["config_id"], "seeds": sorted(c["seeds"]), "required_exposure": c["required_exposure"]}
        for c in sorted(plan["candidates"], key=lambda x: x["config_id"])])
    review["numerical_coverage"] = [
        {"config_id": c["config_id"], "training_recipe_sha256": c["recipe_sha256"],
         "numerical_contract_sha256": digest(bundle["numerical_contracts"][c["config_id"]]),
         "coverage_review_sha256": digest("SYNTHETIC coverage review " + c["config_id"]),
         "intended_precision_context_covered": True}
        for c in plan["candidates"]]


def mutate_receipt(bundle, cid, mutator):
    data = json.loads(bundle["numerical_receipts"][cid]["raw_json"])
    mutator(data)
    raw = canonical_json(data)
    bundle["numerical_receipts"][cid] = {"raw_json": raw}
    bundle["numerical_contracts"][cid]["expected_receipt_sha256"] = sha256(raw)
    rebind_review(bundle)


def synthetic_bundle():
    artifact = build_artifact(NORMALIZED)
    wanted = {"NN_native_native", "SS_native_native", "BB_native_native"}
    descriptors = [{"config_id": "synthetic_future_" + row["historical_config_id"],
                    "family": row["family"], "temporal_pattern": row["temporal_pattern"],
                    "bank_mode": row["bank_mode"], "address_mode": row["address_mode"],
                    "parameter_count": row["features"]["parameter_count"]}
                   for row in artifact["structural_support"] if row["historical_config_id"] in wanted]
    selected = rank_candidates(artifact, descriptors, NORMALIZED)
    gates = [{"metric": "language_bpb", "kind": "language", "direction": "minimize", "threshold": 3.0, "unit": "bits_per_byte"}] + [
        {"metric": name, "kind": "memory", "direction": "maximize", "threshold": 0.9, "unit": "fraction"}
        for name in ("four_paired", "eight_paired", "revision", "unrelated_preservation")]
    plan = {"schema": "cog-shadow-plan-v1", "campaign_id": "SYNTHETIC-INTEGRATION-NOT-A-MODEL-RUN",
            "execution_mode": "shadow", "ridge_effect": "priority_only", "early_stop_enabled": False,
            "cancel_candidate_enabled": False, "reduce_training_allocation_enabled": False,
            "automatic_live_pruning_enable": False, "budget_credit_fraction": 0.0, "training_started": False,
            "shortlist_size": 2, "random_seed": 20261210,
            "adequate_training_rationale": "SYNTHETIC contract values; no actual adequacy or run proposed",
            "split_role": "qualification_development", "protected_test_accessed": False,
            "provenance": {"source_manifest_sha256": digest("SYNTHETIC future sources"),
                           "data_manifest_sha256": digest("SYNTHETIC reviewed data and split manifest"),
                           "selector_manifest_sha256": selected["provenance"]["selector_manifest_sha256"],
                           "coefficient_sha256": selected["provenance"]["coefficient_sha256"],
                           "scaler_sha256": selected["provenance"]["scaler_sha256"],
                           "gate_manifest_sha256": digest(gates)},
            "candidates": [{"config_id": d["config_id"], "seeds": [11, 23, 41],
                            "required_exposure": {"training_targets": 1000, "memory_examples": 100},
                            "source_sha256": digest("SYNTHETIC source " + d["config_id"]),
                            "recipe_sha256": digest("SYNTHETIC intended recipe " + d["config_id"])}
                           for d in descriptors], "gates": gates}
    ledger = resource_fixture([(c["config_id"], s) for c in plan["candidates"] for s in c["seeds"]])
    ledger["campaign_id"] = plan["campaign_id"]
    contracts, receipts = {}, {}
    for candidate in plan["candidates"]:
        cid = candidate["config_id"]
        contract, receipt = numerical_fixture(scope="per_candidate_runtime_gate", config_id=cid)
        data = json.loads(receipt["raw_json"])
        for key, value in (("source_sha256", candidate["source_sha256"]),
                           ("data_manifest_sha256", plan["provenance"]["data_manifest_sha256"])):
            contract[key] = data[key] = value
        # The numerical recipe is distinct from the full training recipe; its
        # reviewed coverage is bound explicitly in the sidecar, never assumed.
        raw = canonical_json(data)
        contract["expected_receipt_sha256"] = sha256(raw)
        contracts[cid], receipts[cid] = contract, {"raw_json": raw}
    review = {"schema": "cog-shadow-quality-review-v1", "campaign_id": plan["campaign_id"],
              "plan_sha256": None, "review_status": "reviewed", "target_unit": "utf8_byte_targets",
              "adequacy_basis": "SYNTHETIC fixture: no actual model budget is justified here",
              "exposure_manifest_sha256": None, "curve_extension_plan_sha256": digest("SYNTHETIC extension plan"),
              "feature_review_sha256": digest("SYNTHETIC source/feature review"), "candidate_manifest_sha256": None,
              "metric_definitions_sha256": digest("SYNTHETIC metric definitions"),
              "threshold_basis_sha256": digest("SYNTHETIC threshold rationale"),
              "gate_roles": {"language": ["language_bpb"], "paired_retrieval": ["four_paired", "eight_paired"],
                             "revision": ["revision"], "unrelated_preservation": ["unrelated_preservation"]},
              "data_isolation_receipt_sha256": digest("SYNTHETIC role isolation"), "numerical_coverage": [],
              "independent_commitment_method": "SYNTHETIC destination; no external commitment was made",
              "independent_commitment_destination": "SYNTHETIC-UNPUBLISHED-RECORD"}
    bundle = {"plan": plan, "descriptors": descriptors, "artifact": artifact, "normalized_path": NORMALIZED,
              "ledger": ledger, "review": review, "numerical_contracts": contracts, "numerical_receipts": receipts}
    rebind_review(bundle)
    return bundle
