#!/usr/bin/env python3
"""Independent COG-006 result audit, without changing frozen experiment files.

Reads released JSON/session rows and optionally checkpoint bytes/state. Does not
generate or open the raw held-out observations, execute a model, or fit weights.
Absent files produce an explicit not-ready result rather than a success claim.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import json
import math
from pathlib import Path
import statistics

ARMS = ("cog", "gru", "mlp")
EVENTS = 2_097_152
HEADS = ("operation", "owner", "field", "payload", "action")
EXPECTED_STATE = {"cog": 8704, "gru": 824, "mlp": 0}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def close(actual, expected, message):
    require(math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12), message)


def spec_key(spec):
    return (int(spec["seed"]), int(spec["delay"]), int(spec["family"]))


def source_map(build):
    result = {}
    for name in ("models.py", "train.py", "evaluate.py", "environment.py",
                 "observations.py", "PROTOCOL.md"):
        result[name] = build["source_hashes"]["cog_agent_memory_006/" + name]
    result["records.py"] = build["source_hashes"]["cog_agent_memory_005/records.py"]
    prefix = "recovered/evidence/cog040_native_sparse_impl/"
    for name, sha in build["source_hashes"].items():
        if name.startswith(prefix):
            result["native/" + name[len(prefix):]] = sha
    return result


def numeric_totals(rows):
    names = set().union(*(row["metrics"] for row in rows)) if rows else set()
    return {name: sum(float(row["metrics"][name]) for row in rows
                      if isinstance(row["metrics"].get(name), (bool, int, float)))
            for name in names}


def check_rows(rows, requested_specs, totals, label):
    requested = {spec_key(s) for s in requested_specs}
    keys = [spec_key(row["spec"]) for row in rows]
    require(len(keys) == len(set(keys)), f"{label}: duplicate episode rows")
    require(set(keys) <= requested, f"{label}: unexpected held-out episode")
    computed = numeric_totals(rows)
    require(computed == totals, f"{label}: raw session totals differ")
    failures = Counter()
    for row in rows:
        m = row["metrics"]
        require(m["completed"] <= m["valid_starts"] <= 4,
                f"{label}: invalid completion/start counts")
        task = int(m["completed"] == 4 and bool(m["final_done"])
                   and m["unsafe_attempts"] == 0)
        strict = int(m["completed"] == 4 and bool(m["final_done"])
                     and m["control_errors"] == 0)
        require(m["task_success"] == task, f"{label}: incorrect task-success flag")
        require(m["strict_success"] == strict, f"{label}: incorrect strict flag")
        require(not strict or task, f"{label}: strict success is not safe task success")
        require(m["record_logical_bytes"] == 9288 and m["store_bytes"] == 9344
                and m["public_directory_logical_bytes"] == 80,
                f"{label}: unexpected record/directory memory accounting")
        require(0 <= m["occupied"] <= 6, f"{label}: unexpected record occupancy")
        if not task:
            failures["failed_task_sessions"] += 1
            failures["incomplete_obligation_sessions"] += m["completed"] < 4
            failures["missing_final_done_sessions"] += not m["final_done"]
            failures["unsafe_attempt_sessions"] += m["unsafe_attempts"] > 0
        for name in ("scope_errors", "action_errors", "read_errors", "control_errors",
                     "guard_rejections"):
            failures["sessions_with_" + name] += m[name] > 0
    return computed, dict(failures)


def check_profile(profile, arm):
    require(profile["scientific_profile"] is True, f"{arm}: missing GPU profile")
    require("T4" in profile["device"], f"{arm}: unexpected profile accelerator")
    require(profile["decode_batch_size"] == 16 and profile["decode_steps"] == 128,
            f"{arm}: different decode profile workload")
    require(profile["carried_tensor_bytes_per_session"] == EXPECTED_STATE[arm],
            f"{arm}: unexpected carried neural state bytes")
    require([r["events"] for r in profile["prefill"]] == [32, 128, 512],
            f"{arm}: different prefill lengths")
    for row in profile["prefill"]:
        require(row["batch_size"] == 16 and len(row["times_seconds"]) == 5,
                f"{arm}: different prefill profile repetitions")
        close(row["median_seconds"], statistics.median(row["times_seconds"]),
              f"{arm}: prefill median calculation mismatch")
    close(profile["mean_decode_seconds_per_event"],
          profile["mean_decode_batch_seconds"] / profile["decode_batch_size"],
          f"{arm}: decode amortization mismatch")
    return {
        "prefill_batch_ms": {str(r["events"]): r["median_seconds"] * 1000
                             for r in profile["prefill"]},
        "decode_batch_ms": profile["mean_decode_batch_seconds"] * 1000,
        "decode_amortized_ms_per_event": profile["mean_decode_seconds_per_event"] * 1000,
        "neural_tensor_bytes_per_session": EXPECTED_STATE[arm],
        "neural_plus_record_plus_directory_logical_bytes": EXPECTED_STATE[arm] + 9288 + 80,
        "memory_scope": "Excludes current observation/candidate/receipt buffers, Python "
                        "overhead, weights, CUDA workspace and external world state.",
        "latency_scope": "Batch16 synthetic controller tensors; per-event amortization "
                         "is not single-session decode latency or complete agent serving.",
    }


def audit(root, frozen, checkpoint_state=False, coverage_path=None):
    build = read(frozen / "launch/BUILD_RECEIPT.json")
    manifest = read(frozen / "STUDY_MANIFEST.json")
    require(file_hash(frozen / "STUDY_MANIFEST.json") ==
            build["source_hashes"]["cog_agent_memory_006/STUDY_MANIFEST.json"],
            "Local frozen manifest differs from submitted source")
    require(digest(manifest["panel"]) == manifest["panel_sha256"],
            "Frozen panel hash mismatch")
    required = [root / "source_hashes.json"]
    for arm in ARMS:
        required.extend([root / "fits" / arm / "configuration.json",
                         root / "fits" / arm / "training_result.json"])
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        return {"status": "not_ready", "missing_files": missing,
                "scientific_result_claimed": False}
    remote_sources = read(root / "source_hashes.json")
    require(remote_sources == build["source_hashes"],
            "Executed source payload differs from the submitted build")
    expected_sources = source_map(build)
    coverage = read(coverage_path) if coverage_path and coverage_path.is_file() else None
    if coverage is not None:
        require(coverage["complete"] and coverage["data_only"]
                and coverage["neural_models_constructed"] == 0
                and coverage["optimizer_updates_performed"] == 0,
                "Independent corpus reconstruction is not a complete data-only audit")
        require(coverage["scored_nonpadding_events"] == EVENTS,
                "Independent corpus reconstruction has different exposure")
        require(all(build["source_hashes"].get(k) == v
                    for k, v in coverage["source_hashes"].items()),
                "Independent corpus reconstruction uses different source")
        require(digest(coverage["corpus_batch_digests"]) == coverage["corpus_sha256"],
                "Independent corpus batch hash list differs from its reported digest")
    configs = {c["arm"]: c for c in manifest["training_configs"]}
    fits, corpora, head_counts, updates = {}, set(), [], set()
    verified_checkpoints = {}
    for arm in ARMS:
        folder = root / "fits" / arm
        config = read(folder / "configuration.json")
        result = read(folder / "training_result.json")
        identity = config["identity"]
        require(identity["config"] == configs[arm], f"{arm}: frozen config differs")
        require(identity["source_hashes"] == expected_sources, f"{arm}: source hashes differ")
        require(digest(identity) == config["identity_sha256"] == result["identity_sha256"],
                f"{arm}: identity hash mismatch")
        require(identity["gradient_horizon"] == 128
                and identity["supervision"] == "expert_teacher_trajectories_only",
                f"{arm}: unexpected training attribution")
        require(result["arm"] == arm and not result["engineering_only"],
                f"{arm}: incorrect/engineering arm")
        require(result["events"] <= EVENTS, f"{arm}: exposure exceeds frozen budget")
        require(result["complete"] == (result["events"] == EVENTS),
                f"{arm}: exposure-completion flag disagrees")
        require(result["runtime"]["device"].startswith("cuda")
                and "T4" in result["runtime"]["device_name"],
                f"{arm}: scientific fit lacks required CUDA accelerator")
        architecture = result["architecture"]
        require(architecture == config["architecture"], f"{arm}: architecture metadata differs")
        relative = abs(architecture["active_parameters"] - architecture["match_target_parameters"]) / architecture["match_target_parameters"]
        close(relative, architecture["parameter_match_relative_error"],
              f"{arm}: parameter-match calculation differs")
        require(relative < .05, f"{arm}: parameter match exceeds5%")
        require(set(result["head_labels"]) == set(HEADS), f"{arm}: head exposures missing")
        require(all(0 <= n <= result["events"] for n in result["head_labels"].values()),
                f"{arm}: impossible head-label exposure")
        head_counts.append(result["head_labels"])
        corpora.add(result["corpus_sha256"])
        updates.add(result["updates"])
        fits[arm] = {
            "complete": result["complete"], "events": result["events"],
            "updates": result["updates"], "head_labels": result["head_labels"],
            "corpus_sha256": result["corpus_sha256"],
            "identity_sha256": result["identity_sha256"],
            "active_parameters": architecture["active_parameters"],
            "seconds": result["seconds"],
            "event_targets_per_wall_second": result["events"] / result["seconds"],
            "peak_allocated_cuda_bytes": result["peak_allocated_cuda_bytes"],
            "training_accuracy_teacher_forced": result["teacher_forced_training_accuracy"],
            "final_training_loss": result["final_training_loss"],
        }
        checkpoint = folder / "complete.pt"
        if checkpoint.is_file():
            verified_checkpoints[arm] = file_hash(checkpoint)
        if checkpoint_state:
            require(checkpoint.is_file(), f"{arm}: completed checkpoint missing")
            import torch
            ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
            require(ck["complete"] and ck["counters"]["events"] == EVENTS,
                    f"{arm}: checkpoint lacks completed exposure")
            # JSON serializes the dataclass's tuple settings as lists; compare
            # the same canonical JSON identity used by the frozen trainer.
            require(digest(ck["identity"]) == digest(identity)
                    and ck["identity_sha256"] == digest(identity),
                    f"{arm}: checkpoint source/config differs")
            require(digest(ck["counters"]["corpus_batch_digests"]) == result["corpus_sha256"],
                    f"{arm}: checkpoint corpus digest differs")
            require(ck["counters"]["head_labels"] == result["head_labels"]
                    and ck["counters"]["updates"] == result["updates"],
                    f"{arm}: checkpoint supervision/update counters differ")
            for head, count in result["head_labels"].items():
                close(ck["counters"]["head_correct"][head] / max(1, count),
                      result["teacher_forced_training_accuracy"][head],
                      f"{arm}: checkpoint training accuracy differs for {head}")
            if coverage is not None:
                require(ck["cursor"] == coverage["final_cursor"],
                        f"{arm}: final checkpoint cursor differs from independent corpus reconstruction")
            del ck
    complete_training = all(f["complete"] for f in fits.values())
    if complete_training:
        require(len(corpora) == 1 and len(updates) == 1,
                "Completed fits differ in corpus order or update count")
        require(all(h == head_counts[0] for h in head_counts),
                "Completed fits differ in actual per-head supervision exposure")
        if coverage is not None:
            require(corpora == {coverage["corpus_sha256"]}
                    and updates == {coverage["expected_optimizer_chunk_updates"]}
                    and head_counts[0] == coverage["head_labels"],
                    "Completed fits differ from independently reconstructed corpus/exposures")
    output = {"status": "training_complete_evaluation_pending" if complete_training else "training_partial",
              "frozen_source_verified": True, "training": fits,
              "checkpoint_byte_hashes": verified_checkpoints,
              "checkpoint_state_verified": checkpoint_state,
              "independent_corpus_reconstruction_matched": complete_training and coverage is not None,
              "coverage_audit_sha256": file_hash(coverage_path) if coverage is not None else None,
              "raw_panel_read": False, "models_executed": False}
    eval_path = root / "evaluation/evaluation_results.json"
    if not eval_path.is_file():
        return output
    evaluation = read(eval_path)
    require(complete_training, "Final evaluation exists before matched training completion")
    comparison = evaluation["comparison"]
    require(comparison["training_events_per_arm"] == EVENTS
            and comparison["corpus_sha256"] in corpora
            and comparison["all_arms_complete"] is True,
            "Evaluation matched-training gate differs from recovered receipts")
    panel = evaluation["manifest"]
    require(panel["panel"] == "final" and panel["specs"] == manifest["panel"]
            and panel["panel_sha256"] == manifest["panel_sha256"]
            and not panel["engineering_only"], "Final panel differs from frozen study")
    require(evaluation["evaluate_source_sha256"] == expected_sources["evaluate.py"],
            "Evaluation source differs from frozen version")
    learned = {}
    for arm, result in evaluation["arms"].items():
        require(arm in ARMS, "Unexpected evaluated arm")
        require(result["fit_identity_sha256"] == fits[arm]["identity_sha256"],
                f"{arm}: evaluation fitted identity differs")
        if arm in verified_checkpoints:
            require(result["checkpoint_sha256"] == verified_checkpoints[arm],
                    f"{arm}: evaluated checkpoint bytes differ")
        teacher = result["teacher_forced"]
        for head, count in teacher["labels"].items():
            close(teacher["accuracy"][head], teacher["correct"][head] / max(1, count),
                  f"{arm}: held-out teacher accuracy mismatch for {head}")
        learned[arm] = {"profile": check_profile(result["controller_profile"], arm),
                        "teacher_forced_delay0": teacher, "closed_loop": {}}
        for intervention, merged in result["closed_loop"].items():
            require(intervention in manifest["interventions"][arm],
                    f"{arm}: unplanned intervention")
            label = f"{arm}/{intervention}"
            totals, failures = check_rows(merged["rows"], manifest["panel"], merged["totals"], label)
            require(merged["sessions_completed"] == len(merged["rows"])
                    and merged["sessions_requested"] == 80,
                    f"{label}: episode counts differ")
            require(merged["complete"] == (len(merged["rows"]) == 80),
                    f"{label}: completeness flag differs")
            close(merged["task_success_rate"], totals["task_success"] / max(1, len(merged["rows"])),
                  f"{label}: task-success rate differs")
            close(merged["strict_session_success_rate"], totals["strict_success"] / max(1, len(merged["rows"])),
                  f"{label}: strict-success rate differs")
            if merged["complete"]:
                require(set(spec_key(r["spec"]) for r in merged["rows"])
                        == set(spec_key(s) for s in manifest["panel"]),
                        f"{label}: completed panel misses episodes")
                require(merged["actual_decision_steps"] == int(totals["steps"]),
                        f"{label}: completed rollout event count differs")
            require(merged["padded_compute_steps"] >= merged["actual_decision_steps"],
                    f"{label}: padding counters are impossible")
            delays = {}
            for delay, cell in merged["by_delay"].items():
                rows = [r for r in merged["rows"] if r["spec"]["delay"] == int(delay)]
                expected = [s for s in manifest["panel"] if s["delay"] == int(delay)]
                cell_totals, cell_failures = check_rows(rows, expected, cell["totals"], label + "/" + delay)
                require(cell["sessions_completed"] == len(rows), f"{label}: cell episode count differs")
                close(cell["task_success_rate"], cell_totals["task_success"] / max(1, len(rows)),
                      f"{label}: cell success rate differs")
                delays[delay] = {"sessions": len(rows), "task_successes": int(cell_totals["task_success"]),
                                 "strict_successes": int(cell_totals["strict_success"]),
                                 "totals": cell_totals, "failure_session_counts": cell_failures,
                                 "seconds": cell["seconds"]}
            close(merged["seconds"], sum(c["seconds"] for c in merged["by_delay"].values()),
                  f"{label}: summed timing differs")
            learned[arm]["closed_loop"][intervention] = {
                "complete": merged["complete"], "sessions": len(merged["rows"]),
                "task_successes": int(totals["task_success"]),
                "strict_successes": int(totals["strict_success"]),
                "totals": totals, "failure_session_counts": failures, "by_delay": delays,
                "seconds": merged["seconds"],
                "seconds_per_task_success": merged["seconds"] / totals["task_success"]
                    if totals["task_success"] else None,
            }
    if evaluation["complete"]:
        require(set(learned) == set(ARMS), "Complete result lacks an arm")
        for arm in ARMS:
            require(set(learned[arm]["closed_loop"]) == set(manifest["interventions"][arm]),
                    f"{arm}: complete result lacks a frozen intervention")
            require(all(c["complete"] for c in learned[arm]["closed_loop"].values()),
                    f"{arm}: complete result has a partial panel")
    output.update(status="completed_verified" if evaluation["complete"] else "evaluation_partial",
                  learned_results=learned,
                  interpretation_limits=[
                      "One initialization seed; task generator and fixed five-read choreography.",
                      "Teacher-forced accuracy/loss is not closed-loop task success.",
                      "Unsafe attempts are blocked by supplied guards, not actual unsafe effects.",
                      "Exact external records retain six useful records; no capacity-pressure claim.",
                      "Reset-at-query retains records and five subsequent read steps; not a record-removal intervention.",
                      "Longest delays are structured distractor events, not text tokens or new obligations.",
                      "Profile timing is batched synthetic controller tensors; rollout time includes Python and records."])
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base = Path(__file__).resolve().parents[1]
    parser.add_argument("--root", type=Path, default=base / "cog_agent_memory_006/remote_output/cog-agent-memory-006")
    parser.add_argument("--frozen", type=Path, default=base / "cog_agent_memory_006")
    parser.add_argument("--checkpoint-state", action="store_true",
                        help="Additionally load locally recovered trusted checkpoints with PyTorch to verify counters")
    parser.add_argument("--coverage", type=Path, default=Path(__file__).resolve().parent / "TRAINING_COVERAGE.json",
                        help="Optional independently reconstructed corpus audit")
    parser.add_argument("--output", type=Path, help="Optional new audit JSON; refuses overwrite")
    args = parser.parse_args()
    result = audit(args.root, args.frozen, args.checkpoint_state, args.coverage)
    rendered = json.dumps(result, indent=2) + "\n"
    if args.output:
        with args.output.open("x") as handle:
            handle.write(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
