"""Reproduce offline preparation and labeled synthetic integration cases only."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import resource
import time

from admission import adjudicate_reviewed_shadow, assess_readiness, lock_reviewed_shadow
from integration_fixtures import rebind_review, synthetic_bundle
from numerical import summarize_current_evidence
from resources import assess_resources, structure003_template
from selector import build_artifact, canonical_bytes, rank_candidates


ROOT = Path(__file__).parent


def write(path, value):
    with Path(path).open("xb") as handle:
        handle.write(canonical_bytes(value))


def synthetic_endpoints(bundle, audit, competent_id):
    start = datetime.fromisoformat(audit["shadow_receipt"]["created_at_utc"]) + timedelta(seconds=1)
    finish = start + timedelta(hours=1)
    rows = []
    for candidate in bundle["plan"]["candidates"]:
        for seed in candidate["seeds"]:
            cid = candidate["config_id"]
            rows.append({"config_id": cid, "seed": seed, "status": "complete",
                         "role": "qualification_development", "protected": False,
                         "source_sha256": candidate["source_sha256"], "recipe_sha256": candidate["recipe_sha256"],
                         "data_manifest_sha256": bundle["plan"]["provenance"]["data_manifest_sha256"],
                         "training_targets": 1000, "memory_examples": 100,
                         "metrics": {gate["metric"]: 2.5 if gate["kind"] == "language" else 0.95 if cid == competent_id else 0.0
                                     for gate in bundle["plan"]["gates"]},
                         "training_started_at_utc": start.isoformat(), "recorded_at_utc": finish.isoformat()})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="New destination; existing evidence is never overwritten")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    wall, cpu = time.perf_counter(), time.process_time()
    source_manifest = json.loads((ROOT / "current_evidence/SOURCE_MANIFEST.json").read_text())
    for entry in source_manifest["sources"]:
        raw = (ROOT / "current_evidence" / entry["file"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == entry["local_sha256"]
        assert len(raw) == entry["local_bytes"]
        if "git_blob_sha" in entry:
            assert hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest() == entry["git_blob_sha"]
    normalized = ROOT / "selector_fixtures/normalized.json"
    artifact = build_artifact(normalized)
    write(args.output_dir / "historical_ridge.json", artifact)
    structure = json.loads((ROOT / "selector_outputs/executed/structure003_declared_architectures_inputs.json").read_text())
    domain = rank_candidates(artifact, structure, normalized)
    write(args.output_dir / "STRUCTURE003_SELECTOR_ABSTENTION.json", domain)
    reservation = structure003_template()
    reservation_result = assess_resources(reservation)
    write(args.output_dir / "STRUCTURE003_UNBOUND_RESERVATION.json", reservation)
    write(args.output_dir / "STRUCTURE003_RESOURCE_ASSESSMENT.json", reservation_result)
    handoff = (ROOT / "numerical_outputs/current_handoff.json").read_bytes()
    original = (ROOT / "numerical_outputs/original_failure_summary.json").read_bytes()
    status = summarize_current_evidence(handoff, original,
        "4a90d75afa0020a51eb52f67016ba2113ba7fe616f7f2598c00a78fd6263340c",
        "841f704130058ff7ccfc8442a8696a93ca0685240eb30f8792039b445364f84c")
    write(args.output_dir / "CURRENT_NUMERICAL_STATUS.json", status)
    campaign = {
        "schema": "cog-shadow-unbound-campaign-v1", "campaign_id": "COG-STRUCTURE-003",
        "status": "UNBOUND", "ready_to_seal": False,
        "source_commit": "21f6b21bd031d5aff58ab6c9a16724047d8a88a5",
        "registered_scope": "https://github.com/FPC-effortless/cdl-attention-experiment/issues/174",
        "candidate_descriptors": structure, "minimum_seed_count_per_arm": 3,
        "actual_seed_list": None, "minimum_full_fit_slots": 12,
        "adequate_training_targets_per_arm": None, "memory_training_examples_per_arm": None,
        "complete_reservation_cost": None, "currency_price_evidence": None,
        "language_threshold": None, "paired_retrieval_thresholds": None,
        "revision_threshold": None, "unrelated_preservation_threshold": None,
        "random_control_seed": None, "primary_shortlist_size": 2,
        "ridge_status": domain["status"], "ridge_ranking": None,
        "new_original_gate_status": status["new_original_gate_status"],
        "blocker_categories": ["numerical_qualification", "adequate_training_and_recipe",
                               "complete_all_arm_resource_reservation", "frozen_joint_competence_gates",
                               "selector_domain_and_feature_mapping", "pretraining_external_commitment"],
        "training_launch_authorized": False, "automatic_live_pruning_enable": False,
        "budget_credit_fraction": 0.0, "realized_savings_fraction": None,
    }
    write(args.output_dir / "STRUCTURE003_UNBOUND_CAMPAIGN.json", campaign)
    cases = {}
    for case in ("missed_joint_candidate", "retained_joint_candidate", "zero_qualifiers", "incomplete_endpoints"):
        bundle = synthetic_bundle()
        bundle["plan"]["campaign_id"] += "--" + case
        bundle["review"]["campaign_id"] = bundle["plan"]["campaign_id"]
        bundle["ledger"]["campaign_id"] = bundle["plan"]["campaign_id"]
        rebind_review(bundle)
        ready = assess_readiness(**bundle, synthetic_fixture_mode=True)
        ranking = ready["selection"]["ranking"]
        chosen = ranking[0] if case == "retained_joint_candidate" else None if case == "zero_qualifiers" else ranking[-1]
        directory = args.output_dir / ("SYNTHETIC_" + case)
        audit = lock_reviewed_shadow(**bundle, output_dir=directory, synthetic_fixture_mode=True)
        endpoints = synthetic_endpoints(bundle, audit, chosen)
        if case == "incomplete_endpoints":
            endpoints.pop()
        result = adjudicate_reviewed_shadow(**bundle, output_dir=directory,
            expected_integration_receipt=audit, endpoints=endpoints)
        serializable = {k: v for k, v in bundle.items() if k != "normalized_path"}
        write(directory / "SYNTHETIC_inputs.json", serializable)
        write(directory / "SYNTHETIC_endpoints.json", endpoints)
        write(directory / "adjudication.json", result)
        cases[case] = {"status": result["status"], "joint_qualified_count": result["joint_qualified_count"],
                       "ridge_excludes_any_qualified": result["policies"]["ridge"]["excludes_any_qualified"],
                       "exact_uniform_random_reference": result["exact_uniform_random_reference"]}
    assert cases["missed_joint_candidate"]["ridge_excludes_any_qualified"] is True
    assert cases["retained_joint_candidate"]["ridge_excludes_any_qualified"] is False
    assert cases["zero_qualifiers"]["joint_qualified_count"] == 0
    assert cases["incomplete_endpoints"]["joint_qualified_count"] is None
    summary = {"real_campaign_bound": False, "neural_training_runs": 0, "protected_evaluation_accessed": False,
               "current_cohort_ridge_status": domain["status"], "current_resource_reservation_ready": reservation_result["reservation_ready"],
               "current_new_numerical_gate_status": status["new_original_gate_status"],
               "synthetic_integration_cases": cases, "budget_credit_fraction": 0.0, "realized_savings_fraction": None}
    write(args.output_dir / "SUMMARY.json", summary)
    receipt = {"scope": "This offline preparation process, excluding interpreter startup and final receipt serialization",
               "wall_seconds": time.perf_counter() - wall, "process_cpu_seconds": time.process_time() - cpu,
               "whole_process_peak_rss_kib_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               "neural_training_runs": 0, "gpu_training_seconds": 0,
               "energy_joules": None, "currency_cost": None,
               "entire_research_session_cpu_or_tool_cost": None,
               "synthetic_endpoint_timestamps_are_not_measured_execution_times": True}
    write(args.output_dir / "RESOURCE_RECEIPT.json", receipt)
    print(json.dumps({"summary": summary, "local_resource_receipt": receipt}, indent=2))


if __name__ == "__main__":
    main()
