"""One-command historical replay plus explicitly synthetic multi-policy checks."""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import resource
import time

import journal
import outcomes
import policies
import scenarios
import trajectory_cost


ROOT = Path(__file__).parent
FAMILIES = {"native": "native_recurrent", "walsh": "structured_recurrent", "band": "structured_recurrent",
            "dense_small": "dense_recurrent", "transformer": "attention"}


def write(path, value):
    with Path(path).open("xb") as handle:
        handle.write(policies.canonical_bytes(value))


def mean(values):
    return math.fsum(v / len(values) for v in values)


def archive_contract(seed):
    manifest = policies.synthetic_manifest()
    manifest.update(campaign_id="ARCHIVED-WALSH-EQUAL-TIME-001", panel_id=f"ARCHIVED-WALSH-SEED-{seed}",
                    observation_mode="single_seed", seed_ids=[seed],
                    candidates=[{"config_id": cid, "stratum": family} for cid, family in sorted(FAMILIES.items())],
                    prefix_milestones=[15, 30], terminal_horizon=60, prefix_cutoff=15,
                    halving_rungs=[{"milestone": 15, "survivors": 3}, {"milestone": 30, "survivors": 2}],
                    curve_cutoff=30, diversity_cutoff=15, diversity_quotas={"native_recurrent": 1},
                    ridge={"status": "abstain_out_of_domain", "ranking": None,
                           "decision_sha256": policies.digest("No verified SEARCH ridge mapping for Walsh/A0 cohort")})
    spec = {"schema": "cog-shadow-panel-endpoints-v1", "panel_id": manifest["panel_id"],
            "candidate_ids": sorted(FAMILIES), "seed_ids": [seed], "terminal_horizon": 60,
            "data_role": "historical_development", "evidence_class": "archived_development",
            "adequacy_status": "screening_only", "language_gate_bpb": None, "memory_gates": {},
            "minimum_training_targets": 0, "minimum_memory_examples": 0}
    provenance = {"evidence_class": "archived_development", "data_role": "historical_development",
                  "source_sha256": trajectory_cost.PINNED_WALSH_SHA256,
                  "source_description": "Pinned Walsh archive; policy replay after original training already completed"}
    return manifest, spec, provenance


def exact_random_references(manifest, spec, endpoints, ledger):
    ids = sorted(spec["candidate_ids"])
    choices = {f"subset_{i:02d}": list(pair) for i, pair in enumerate(combinations(ids, 2))}
    scored = outcomes.adjudicate(spec, endpoints, choices)
    results = {}
    for mode in ("prerun", "after_prefix"):
        paths = []
        for name, chosen in choices.items():
            stages = [] if mode == "prerun" else [{"rung": manifest["prefix_cutoff"], "active_ids": ids}]
            stages.append({"rung": manifest["terminal_horizon"], "active_ids": chosen})
            paths.append({"policy_id": name, "status": "selected", "stages": stages, "final_horizon_reached": True})
        costs = trajectory_cost.assess_trajectories(ledger, paths)
        results[mode] = {
            "subset_count": len(choices), "subsets_are_independent_experiments": False,
            "mean_language_regret_bpb": mean([r["language_regret_bpb"] for r in scored["policies"].values()]),
            "probability_retaining_language_winner": mean([float(r["retains_language_winner"]) for r in scored["policies"].values()]),
            "nominal_training_seconds": mean([p["nominal_training_seconds"] for p in costs["hypothetical_policies"]]),
            "recorded_training_seconds": mean([p["recorded_work"]["aggregate"]["training_seconds"]["total"] for p in costs["hypothetical_policies"]]),
            "recorded_training_gpu_seconds": mean([p["recorded_work"]["aggregate"]["training_gpu_seconds"]["total"] for p in costs["hypothetical_policies"]]),
            "complete_policy_cost": None, "realized_savings_fraction": None,
        }
    return results


def run_archive(out):
    path = ROOT / "historical_inputs/WALSH002_gpu_equal_time.json"
    ledger = trajectory_cost.from_walsh_archive(path)
    raw = json.loads(path.read_text())
    write(out / "ARCHIVED_ALL_ARM_RESOURCES.json", trajectory_cost.assess_trajectories(ledger, []))
    panels = []
    for seed in (17, 29, 43):
        manifest, spec, provenance = archive_contract(seed)
        directory = out / f"ARCHIVED_WALSH_seed_{seed}"
        head = journal.start(manifest, spec, provenance, directory)
        fits = {r["arm"]: r for r in raw["results"] if r["seed"] == seed}
        for rung in manifest["prefix_milestones"]:
            batch = []
            for cid, fit in sorted(fits.items()):
                observation = next(o for o in fit["observations"] if o["budget_seconds"] == rung)
                batch.append({"config_id": cid, "seed": seed, "milestone": rung,
                              "training_seconds": observation["training_seconds"], "training_targets": observation["targets"],
                              "language_bpb": observation["validation"]["bpb"]})
            head = journal.append_prefix(directory, head, batch)
        endpoints = []
        for cid, fit in sorted(fits.items()):
            terminal = next(o for o in fit["observations"] if o["budget_seconds"] == 60)
            endpoints.append({"config_id": cid, "seed": seed, "status": "complete", "resource_horizon": 60,
                              "role": "historical_development", "protected": False, "training_targets": terminal["targets"],
                              "memory_examples": None, "language_bpb": terminal["validation"]["bpb"], "memory": None})
        head, adjudication = journal.append_endpoints(directory, head, endpoints)
        records = journal.load(directory, head)
        state = records[-1]["state"]
        seed_ledger = trajectory_cost.for_seed(ledger, seed)
        accounting = trajectory_cost.assess_trajectories(seed_ledger, policies.policy_paths(manifest, state))
        random_reference = exact_random_references(manifest, spec, endpoints, seed_ledger)
        write(directory / "HEAD.json", head)
        write(directory / "ACCOUNTING.json", accounting)
        write(directory / "EXACT_RANDOM_REFERENCE.json", random_reference)
        panels.append({"seed": seed, "state": state, "adjudication": adjudication,
                       "accounting": accounting, "random_reference": random_reference})
    summary = []
    for policy in policies.POLICY_IDS:
        decisions = [p["state"]["policies"][policy] for p in panels]
        scores = [p["adjudication"]["policies"][policy] for p in panels]
        costs = [next(x for x in p["accounting"]["hypothetical_policies"] if x["policy_id"] == policy) for p in panels]
        selected = all(p["status"] == "selected" for p in decisions)
        summary.append({"policy": policy, "status": "selected" if selected else decisions[0]["status"],
                        "reason": decisions[0]["reason"], "seed_panels": 3,
                        "mean_language_regret_bpb": mean([x["language_regret_bpb"] for x in scores]) if selected else None,
                        "mean_nominal_training_seconds": mean([x["nominal_training_seconds"] for x in costs]) if selected else None,
                        "mean_recorded_training_seconds": mean([x["recorded_work"]["aggregate"]["training_seconds"]["total"] for x in costs]) if selected else None,
                        "finalists_by_seed": {str(p["seed"]): p["state"]["policies"][policy]["finalists"] for p in panels},
                        "memory_quality": None, "complete_policy_cost": None, "realized_savings_fraction": None})
    exact = {mode: {key: mean([p["random_reference"][mode][key] for p in panels])
                    for key in ("mean_language_regret_bpb", "probability_retaining_language_winner", "nominal_training_seconds", "recorded_training_seconds")}
             for mode in ("prerun", "after_prefix")}
    reference = {r["policy"]: r for r in csv.DictReader((ROOT / "historical_inputs/COG_SELECTION002_continuation_summary.csv").open())}
    checks = []
    for current, old in (("prefix_loss", "prefix15_2"), ("successive_halving", "successive_halving_5_3_2")):
        row = next(r for r in summary if r["policy"] == current)
        for now_field, old_field in (("mean_language_regret_bpb", "language_regret_bpb"), ("mean_recorded_training_seconds", "recorded_training_seconds")):
            difference = abs(row[now_field] - float(reference[old][old_field]))
            assert difference < 1e-9
            checks.append({"policy": current, "field": now_field, "absolute_difference": difference})
    for mode, old in (("prerun", "random_prerun_2"), ("after_prefix", "random_prefix15_2")):
        for now_field, old_field in (("mean_language_regret_bpb", "language_regret_bpb"), ("recorded_training_seconds", "recorded_training_seconds")):
            difference = abs(exact[mode][now_field] - float(reference[old][old_field]))
            assert difference < 1e-9
            checks.append({"policy": "exact_random_" + mode, "field": now_field, "absolute_difference": difference})
    result = {"evidence_class": "archived_development", "adequacy_status": "screening_only",
              "summaries": summary, "exact_uniform_random_references": exact,
              "unchanged_prior_results_reproduced": checks, "seed_panels_are_independent_campaigns": False,
              "new_four_prefix_curve_rule_ineligible": True, "original_two_point_curve_results_preserved": True,
              "ridge_transfer_supported": False, "memory_capability_evidence_available": False}
    write(out / "ARCHIVED_POLICY_SUMMARY.json", result)
    csv_fields = ["policy", "status", "reason", "mean_language_regret_bpb", "mean_nominal_training_seconds", "mean_recorded_training_seconds", "memory_quality", "complete_policy_cost", "realized_savings_fraction"]
    with (out / "ARCHIVED_POLICY_SUMMARY.csv").open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows({k: row[k] for k in csv_fields} for row in summary)
    return result


def run_constructed_worlds(out):
    manifest, spec, provenance, binding = scenarios.scenario_contract()
    ledger = scenarios.scenario_ledger(manifest)
    states, summaries = [], {}
    for world in ("late_memory_capable", "no_joint_qualifier", "only_fast_capable"):
        directory = out / ("SYNTHETIC_" + world)
        head = journal.start(manifest, spec, provenance, directory, **binding)
        for i in range(4):
            head = journal.append_prefix(directory, head, scenarios.scenario_prefix(manifest, i))
        states.append(journal.load(directory, head)[-1]["state"])
        head, outcome = journal.append_endpoints(directory, head, scenarios.scenario_endpoints(manifest, spec, world))
        accounting = trajectory_cost.assess_trajectories(ledger, policies.policy_paths(manifest, states[-1]))
        write(directory / "HEAD.json", head)
        write(directory / "ACCOUNTING.json", accounting)
        summaries[world] = {"status": outcome["status"], "joint_qualified_count": outcome["joint_qualified_count"],
                            "policies": outcome["policies"],
                            "hypothetical_training_gpu_seconds": {p["policy_id"]: p["recorded_work"]["aggregate"]["training_gpu_seconds"]["total"]
                                                                  if p["recorded_work"] is not None else None for p in accounting["hypothetical_policies"]},
                            "actual_all_arm_training_gpu_seconds": accounting["actual_all_arm"]["aggregate"]["training_gpu_seconds"]["total"]}
    assert all(state == states[0] for state in states)
    assert summaries["late_memory_capable"]["policies"]["successive_halving"]["excludes_any_joint_qualifier"] is True
    assert summaries["late_memory_capable"]["policies"]["diversity_preserving"]["excludes_any_joint_qualifier"] is False
    assert summaries["no_joint_qualifier"]["policies"]["successive_halving"]["joint_qualifier_miss_rate"] is None
    assert summaries["only_fast_capable"]["hypothetical_training_gpu_seconds"]["diversity_preserving"] > summaries["only_fast_capable"]["hypothetical_training_gpu_seconds"]["prefix_loss"]
    result = {"evidence_class": "synthetic_fixture", "same_prefixes_identical_all_policy_states": True,
              "memory_success_rate_in_real_COG_not_estimated": True, "constructed_worlds": summaries}
    write(out / "SYNTHETIC_WORLD_SUMMARY.json", result)
    impossible = deepcopy(manifest)
    impossible["diversity_quotas"] = {s: 1 for s in {c["stratum"] for c in manifest["candidates"]}}
    infeasible = policies.initialize(impossible)["policies"]["diversity_preserving"]
    assert infeasible["status"] == "abstained"
    write(out / "SYNTHETIC_ALL_STRATA_INFEASIBLE.json", infeasible)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="New output directory; no historical evidence is overwritten")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    wall, cpu = time.perf_counter(), time.process_time()
    for entry in json.loads((ROOT / "historical_inputs/SOURCE_MANIFEST.json").read_text())["files"]:
        raw = (ROOT / "historical_inputs" / entry["file"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == entry["sha256"] and len(raw) == entry["bytes"]
    archived = run_archive(args.output_dir)
    synthetic = run_constructed_worlds(args.output_dir)
    report = {"scope": "This offline replay and synthetic demonstration process only; excludes interpreter startup and final serialization",
              "wall_seconds": time.perf_counter() - wall, "process_cpu_seconds": time.process_time() - cpu,
              "whole_process_peak_rss_kib_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              "new_neural_training_runs": 0, "gpu_execution_seconds": 0, "energy_joules": None,
              "currency_cost": None, "whole_research_session_cost": None, "budget_credit_fraction": 0.0,
              "realized_savings_fraction": None, "prospective_campaign_bound": False}
    write(args.output_dir / "EXECUTION_RESOURCE_RECEIPT.json", report)
    print(json.dumps({"historical_policy_summaries": archived["summaries"],
                      "exact_uniform_random_references": archived["exact_uniform_random_references"],
                      "constructed_worlds_identical_prefix_choices": synthetic["same_prefixes_identical_all_policy_states"],
                      "execution": report}, indent=2))


if __name__ == "__main__":
    main()
