"""All-arm shadow resources and conditional trajectory replay, without training.

Recorded cumulative quantities can price the work on the same archived
trajectory. They cannot price a new stopping/resumption intervention or establish
avoided resource use, an invoice, a makespan, or equivalent compute across GPUs.
"""
from __future__ import annotations

import hashlib
from copy import deepcopy
import json
import math
from pathlib import Path


PINNED_WALSH_SHA256 = "aad46aa9a1c6fba06e74f7b4e560c9b9e496a0def4fa44bab1263fed7c920699"
COUNTERS = ("training_seconds", "training_targets", "evaluation_seconds", "evaluation_targets", "checkpoint_seconds")
INTEGER_COUNTERS = {"training_targets", "evaluation_targets"}
PHASES = ("setup_seconds", "warmup_seconds", "evaluation_seconds", "checkpoint_seconds", "logging_seconds")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _number(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value) and value >= 0
    except OverflowError:
        return False


def _integer(value, minimum=0):
    return type(value) is int and _number(value) and value >= minimum


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _sum(values):
    values = list(values)
    try:
        value = sum(values) if all(type(v) is int for v in values) else math.fsum(values)
    except (OverflowError, ValueError) as exc:
        raise ValueError("Resource arithmetic overflow") from exc
    _require(_number(value), "Resource arithmetic overflow")
    return value


def _product(a, b):
    try:
        value = a * b
    except OverflowError as exc:
        raise ValueError("Resource arithmetic overflow") from exc
    _require(_number(value), "Resource arithmetic overflow")
    return value


def _quantity_summary(values):
    known = [v for v in values if v is not None]
    return {"known_subtotal": _sum(known), "total": _sum(known) if len(known) == len(values) else None,
            "known_entries": len(known), "required_entries": len(values)}


def _validate(ledger):
    keys = {"schema", "campaign_id", "evidence_class", "source_sha256", "rung_unit", "rungs",
            "candidates", "trials", "shared_events", "scope"}
    _require(isinstance(ledger, dict) and set(ledger) == keys, "Unexpected trajectory ledger fields")
    _require(ledger["schema"] == "cog-shadow-trajectories-v1" and _text(ledger["campaign_id"]), "Invalid ledger identity")
    _require(ledger["evidence_class"] in {"archived_measured", "declared_measured", "synthetic_fixture"}, "Invalid evidence class")
    _require(isinstance(ledger["source_sha256"], str) and len(ledger["source_sha256"]) == 64
             and all(c in "0123456789abcdef" for c in ledger["source_sha256"]), "Source digest required")
    _require(ledger["rung_unit"] in {"nominal_training_seconds", "training_targets"}, "Explicit supported rung unit required")
    _require(_text(ledger["scope"]), "Timing scope required")
    rungs = ledger["rungs"]
    _require(isinstance(rungs, list) and rungs and all(_number(x) and x > 0 for x in rungs)
             and all(a < b for a, b in zip(rungs, rungs[1:])), "Rungs must be positive, distinct and increasing")
    if ledger["rung_unit"] == "training_targets":
        _require(all(_integer(rung, 1) for rung in rungs), "Target-count rungs must be positive integers")
    candidates = {}
    _require(isinstance(ledger["candidates"], list) and ledger["candidates"], "Candidate inventory required")
    for c in ledger["candidates"]:
        _require(isinstance(c, dict) and set(c) == {"config_id", "required_seeds", "hardware", "device_count", "target_unit"},
                 "Malformed candidate resource identity")
        cid = c["config_id"]
        _require(_text(cid) and cid not in candidates, "Duplicate or invalid candidate ID")
        seeds = c["required_seeds"]
        _require(isinstance(seeds, list) and seeds and all(_integer(s) for s in seeds)
                 and len(seeds) == len(set(seeds)), "Explicit distinct seed inventory required")
        _require(c["hardware"] is None or _text(c["hardware"]), "Invalid hardware identity")
        _require(c["device_count"] is None or _integer(c["device_count"], 1), "Invalid active device count")
        _require(c["target_unit"] in {"utf8_byte_targets", "subword_targets"}, "Unknown target unit")
        candidates[cid] = c
    trials = {}
    _require(isinstance(ledger["trials"], list), "Trial list required")
    for trial in ledger["trials"]:
        _require(isinstance(trial, dict) and set(trial) == {"config_id", "seed", "status", "observations",
                 "local_fit_seconds", "full_phase_seconds", "warmup_targets"}, "Malformed trial resource record")
        cid, seed = trial["config_id"], trial["seed"]
        _require(cid in candidates and _integer(seed) and seed in candidates[cid]["required_seeds"], "Unexpected candidate or seed")
        _require((cid, seed) not in trials, "Duplicate candidate/seed record")
        _require(trial["status"] in {"complete", "failed", "incomplete"}, "Invalid recorded trial status")
        for key in ("local_fit_seconds", "warmup_targets"):
            value = trial[key]
            _require(value is None or (_integer(value) if key == "warmup_targets" else _number(value)), "Invalid full-fit quantity")
        phases = trial["full_phase_seconds"]
        _require(isinstance(phases, dict) and set(phases) == set(PHASES), "Full phase inventory required, including explicit unknowns")
        _require(all(x is None or _number(x) for x in phases.values()), "Invalid full phase quantity")
        obs, previous = {}, {field: None for field in COUNTERS}
        previous_rung = 0
        _require(isinstance(trial["observations"], list), "Observations must be a list")
        for row in trial["observations"]:
            _require(isinstance(row, dict) and set(row) == {"rung", *COUNTERS}, "Observations accept resource counters only")
            rung = row["rung"]
            _require(type(rung) in (int, float) and rung in rungs and rung > previous_rung, "Unknown, duplicate or unordered rung")
            for field in COUNTERS:
                value = row[field]
                _require(value is None or (_integer(value) if field in INTEGER_COUNTERS else _number(value)), "Invalid cumulative counter: " + field)
                if value is not None:
                    if previous[field] is not None:
                        _require(value >= previous[field], "Cumulative resource counter decreased: " + field)
                    previous[field] = value
            crossing_counter = "training_seconds" if ledger["rung_unit"] == "nominal_training_seconds" else "training_targets"
            _require(row[crossing_counter] is None or row[crossing_counter] >= rung,
                     "Recorded resource does not reach its declared rung")
            obs[rung] = row
            previous_rung = rung
        if rungs[-1] in obs:
            terminal = obs[rungs[-1]]
            train = terminal["training_seconds"]
            local = trial["local_fit_seconds"]
            if train is not None and local is not None:
                _require(local + 1e-7 >= train, "Full local time shorter than recorded training")
                if all(v is not None for v in phases.values()):
                    _require(local + 1e-7 >= _sum([train, *phases.values()]), "Full phases double count or exceed local duration")
            for key in ("evaluation_seconds", "checkpoint_seconds"):
                if terminal[key] is not None and phases[key] is not None:
                    _require(math.isclose(terminal[key], phases[key], rel_tol=1e-9, abs_tol=1e-7), "Terminal and full phase counters disagree")
        trials[cid, seed] = (trial, obs)
    events, seen = [], set()
    _require(isinstance(ledger["shared_events"], list), "Shared event list required")
    for event in ledger["shared_events"]:
        _require(isinstance(event, dict) and set(event) == {"event_id", "seconds", "scope", "included_in_fit_totals",
                 "evaluation_targets", "target_unit"}, "Malformed shared event")
        _require(_text(event["event_id"]) and event["event_id"] not in seen and _text(event["scope"]), "Duplicate or invalid shared event")
        _require(event["included_in_fit_totals"] is False, "Shared event would double count fit time")
        _require(event["seconds"] is None or _number(event["seconds"]), "Invalid shared duration")
        _require(event["evaluation_targets"] is None or _integer(event["evaluation_targets"]), "Invalid shared evaluation target count")
        _require(event["target_unit"] in {"utf8_byte_targets", "subword_targets", None}, "Invalid shared target unit")
        _require(event["evaluation_targets"] is None or event["target_unit"] is not None, "Known target count requires units")
        events.append(event)
        seen.add(event["event_id"])
    return candidates, trials, events


def _aggregate(ledger, candidates, requested, trials, require_complete=False):
    values = {field: [] for field in COUNTERS}
    gpu_values, units, evaluation_units, hardware_values, per_fit, missing = [], {}, {}, {}, [], []
    for cid, seed, rung in requested:
        entry = trials.get((cid, seed))
        trial, observations = entry if entry else (None, {})
        row = observations.get(rung)
        identity = {"config_id": cid, "seed": seed, "rung": rung}
        if row is None:
            missing.append(dict(identity, reason="missing_observation"))
        if require_complete and (trial is None or trial["status"] != "complete"):
            missing.append(dict(identity, reason="trial_not_complete"))
        if require_complete and rung != ledger["rungs"][-1]:
            missing.append(dict(identity, reason="full_endpoint_missing_latest_spend_retained"))
        resource = {k: row[k] if row else None for k in COUNTERS}
        for field in COUNTERS:
            values[field].append(resource[field])
        count, hardware = candidates[cid]["device_count"], candidates[cid]["hardware"]
        gpu = None if count is None or resource["training_seconds"] is None else _product(count, resource["training_seconds"])
        gpu_values.append(gpu)
        hardware_values.setdefault(hardware or "UNKNOWN_HARDWARE", []).append(gpu)
        units.setdefault(candidates[cid]["target_unit"], []).append(resource["training_targets"])
        evaluation_units.setdefault(candidates[cid]["target_unit"], []).append(resource["evaluation_targets"])
        per_fit.append(dict(identity, **resource, active_device_count=count, hardware=hardware,
                            training_gpu_seconds=gpu, recorded_trial_status=trial["status"] if trial else None))
    aggregate = {k: _quantity_summary(v) for k, v in values.items()}
    aggregate["training_gpu_seconds"] = _quantity_summary(gpu_values)
    aggregate["training_gpu_seconds_by_hardware"] = {k: _quantity_summary(v) for k, v in hardware_values.items()}
    aggregate["training_targets_by_unit"] = {k: _quantity_summary(v) for k, v in units.items()}
    aggregate["evaluation_targets_by_unit"] = {k: _quantity_summary(v) for k, v in evaluation_units.items()}
    if len(units) != 1:
        aggregate["training_targets"]["total"] = None
        aggregate["training_targets"]["known_subtotal"] = None
        aggregate["evaluation_targets"]["total"] = None
        aggregate["evaluation_targets"]["known_subtotal"] = None
    if require_complete and missing:
        # Latest observed paid work is a known subtotal, not the final bill.
        for field in (*COUNTERS, "training_gpu_seconds"):
            aggregate[field]["total"] = None
        for group in ("training_gpu_seconds_by_hardware", "training_targets_by_unit", "evaluation_targets_by_unit"):
            for item in aggregate[group].values():
                item["total"] = None
    return {"aggregate": aggregate, "per_fit": per_fit, "missing": missing,
            "complete_recorded_training": not missing and aggregate["training_seconds"]["total"] is not None
            and aggregate["training_gpu_seconds"]["total"] is not None
            and all(v["total"] is not None for v in aggregate["training_targets_by_unit"].values())}


def _actual(ledger, candidates, trials, events):
    horizon = ledger["rungs"][-1]
    requests = []
    for cid, c in sorted(candidates.items()):
        for seed in sorted(c["required_seeds"]):
            entry = trials.get((cid, seed))
            observations = entry[1] if entry else {}
            requests.append((cid, seed, max(observations) if observations else horizon))
    result = _aggregate(ledger, candidates, requests, trials, require_complete=True)
    local, warmup, warmup_units, phase = [], [], {}, {p: [] for p in PHASES}
    residuals = []
    for cid, seed, _ in requests:
        trial, observations = trials.get((cid, seed), (None, {}))
        local.append(trial["local_fit_seconds"] if trial else None)
        warmup.append(trial["warmup_targets"] if trial else None)
        warmup_units.setdefault(candidates[cid]["target_unit"], []).append(warmup[-1])
        for p in PHASES:
            phase[p].append(trial["full_phase_seconds"][p] if trial else None)
        terminal = observations.get(horizon)
        if trial and terminal and local[-1] is not None and terminal["training_seconds"] is not None and all(v is not None for v in trial["full_phase_seconds"].values()):
            residuals.append(max(0.0, local[-1] - _sum([terminal["training_seconds"], *trial["full_phase_seconds"].values()])))
        else:
            residuals.append(None)
    local_summary = _quantity_summary(local)
    shared_summary = _quantity_summary([e["seconds"] for e in events])
    warmup_summary = _quantity_summary(warmup)
    if len(warmup_units) != 1:
        warmup_summary["known_subtotal"] = warmup_summary["total"] = None
    shared_eval_units = {}
    for event in events:
        shared_eval_units.setdefault(event["target_unit"] or "UNKNOWN_UNIT", []).append(event["evaluation_targets"])
    combined_eval_units = {}
    for unit in set(result["aggregate"]["evaluation_targets_by_unit"]) | set(shared_eval_units):
        fit_summary = result["aggregate"]["evaluation_targets_by_unit"].get(unit, _quantity_summary([]))
        shared = _quantity_summary(shared_eval_units.get(unit, []))
        combined_eval_units[unit] = {"known_subtotal": _sum([fit_summary["known_subtotal"], shared["known_subtotal"]]),
            "total": None if fit_summary["total"] is None or shared["total"] is None else _sum([fit_summary["total"], shared["total"]])}
    result.update(scope="Actual all-arm recorded work, invariant across hypothetical policy paths",
                  expected_fits=len(requests), local_fit_seconds_sum=local_summary,
                  full_phase_seconds={p: _quantity_summary(v) for p, v in phase.items()},
                  local_unclassified_seconds=_quantity_summary(residuals), warmup_targets_not_scientific_exposure=warmup_summary,
                  warmup_targets_by_unit={k: _quantity_summary(v) for k, v in warmup_units.items()},
                  shared_events=events, shared_seconds=shared_summary,
                  shared_evaluation_targets_by_unit={k: _quantity_summary(v) for k, v in shared_eval_units.items()},
                  recorded_fit_and_shared_evaluation_targets_by_unit=combined_eval_units,
                  summed_local_and_shared_seconds=None if local_summary["total"] is None or shared_summary["total"] is None else _sum([local_summary["total"], shared_summary["total"]]),
                  summed_durations_are_makespan=False, campaign_makespan_seconds=None,
                  allocated_gpu_seconds=None, billed_gpu_seconds=None,
                  complete_campaign_cost=None, complete_lifetime_cost=None, currency=None,
                  energy_joules=None, training_flops=None,
                  unknown_cost_components=["allocated and idle occupancy", "provider invoices and applicable rates",
                    "external storage and transfer", "complete failure/retry acquisition history",
                    "selector/controller and independent confirmation costs", "integrated energy and executed FLOPs"],
                  budget_credit_fraction=0.0, realized_savings_fraction=None)
    return result


def _policy(ledger, candidates, trials, path, actual):
    _require(isinstance(path, dict) and {"policy_id", "stages"} <= set(path)
             and set(path) <= {"policy_id", "status", "reason", "stages", "final_horizon_reached"}, "Malformed hypothetical policy path")
    _require(_text(path["policy_id"]), "Policy ID required")
    status = path.get("status")
    _require(status is None or _text(status), "Invalid policy status")
    _require(path.get("reason") is None or _text(path["reason"]), "Invalid policy reason")
    _require("final_horizon_reached" not in path or type(path["final_horizon_reached"]) is bool, "Invalid final-horizon flag")
    result = {"policy_id": path["policy_id"], "declared_policy_status": status, "reason": path.get("reason"),
              "scope": "Counterfactual work on the unchanged recorded trajectory; never actual stopped execution",
              "budget_credit_fraction": 0.0, "realized_savings_fraction": None,
              "complete_counterfactual_cost": None, "counterfactual_cost_upper_bound": None,
              "pause_resume_selector_overhead": None, "hypothetical_makespan_seconds": None,
              "assumptions": ["Same training trajectory and already-recorded checkpoints",
                              "No evidence that interruption, restart or altered scheduling preserves these outcomes",
                              "Full-run overhead is not prorated or used as a future upper bound"]}
    stages = path["stages"]
    if stages is None:
        _require(status not in {"selected", "complete"}, "Selected policy cannot have no path")
        _require(path.get("final_horizon_reached", False) is False, "Unavailable policy cannot reach a horizon")
        result.update(status="unavailable_policy_path", stages=None, recorded_work=None, nominal_training_seconds=None,
                      final_horizon_reached=False, complete_selector_result=False)
        return result
    _require(status != "ineligible", "Pre-run ineligible policy cannot claim a work path")
    _require(isinstance(stages, list) and stages, "Nonempty path required; use null for unavailable policy")
    previous_ids, previous_rung = None, 0
    last_rung, records, path_missing = {}, [], []
    previous_counters = {}
    for stage in stages:
        _require(isinstance(stage, dict) and set(stage) == {"rung", "active_ids"}, "Malformed policy stage")
        rung, active = stage["rung"], stage["active_ids"]
        _require(type(rung) in (int, float) and rung in ledger["rungs"] and rung > previous_rung, "Policy stage must reach a distinct increasing recorded rung")
        _require(isinstance(active, list) and active and all(_text(cid) and cid in candidates for cid in active)
                 and len(active) == len(set(active)), "Invalid stage candidate inventory")
        ids = set(active)
        _require(previous_ids is None or ids <= previous_ids, "Hypothetically eliminated candidates cannot reenter")
        deltas = []
        for cid in sorted(ids):
            last_rung[cid] = rung
            for seed in sorted(candidates[cid]["required_seeds"]):
                entry = trials.get((cid, seed))
                row = entry[1].get(rung) if entry else None
                identity = {"config_id": cid, "seed": seed, "rung": rung}
                if row is None:
                    path_missing.append(dict(identity, reason="requested_stage_not_recorded"))
                prev = previous_counters.get((cid, seed), {k: 0 for k in COUNTERS})
                current = {k: row[k] if row else None for k in COUNTERS}
                delta = {k: None if current[k] is None or prev[k] is None else current[k] - prev[k] for k in COUNTERS}
                _require(all(v is None or _number(v) for v in delta.values()), "Invalid stage difference")
                count = candidates[cid]["device_count"]
                delta["training_gpu_seconds"] = None if count is None or delta["training_seconds"] is None else _product(count, delta["training_seconds"])
                deltas.append(dict(identity, incremental=delta))
                previous_counters[cid, seed] = current
        records.append({"rung": rung, "active_ids": sorted(ids), "per_fit_incremental": deltas,
                        "incremental_training_seconds": _quantity_summary([r["incremental"]["training_seconds"] for r in deltas])})
        previous_ids, previous_rung = ids, rung
    reached = previous_rung == ledger["rungs"][-1]
    if status in {"selected", "complete", "proposed"} or status is None:
        _require(reached, "A selected hypothetical path must reach the declared terminal horizon")
    if "final_horizon_reached" in path:
        _require(path["final_horizon_reached"] == reached, "Declared horizon flag disagrees with funded path")
    completed_selector = reached and status not in {"pending", "abstained"}
    requests = [(cid, seed, rung) for cid, rung in sorted(last_rung.items()) for seed in sorted(candidates[cid]["required_seeds"])]
    charged = _aggregate(ledger, candidates, requests, trials)
    charged["missing"].extend(path_missing)
    charged["complete_recorded_training"] = charged["complete_recorded_training"] and not path_missing
    nominal = None
    if ledger["rung_unit"] == "nominal_training_seconds":
        nominal = _sum([_product(rung, len(candidates[cid]["required_seeds"])) for cid, rung in last_rung.items()])
    full_training = actual["aggregate"]["training_seconds"]["total"]
    selected_training = charged["aggregate"]["training_seconds"]["total"]
    path_status = ("conditional_recorded_path" if charged["complete_recorded_training"] else "incomplete_recorded_path") if completed_selector else (
                   "conditional_recorded_partial_path" if charged["complete_recorded_training"] else "incomplete_recorded_partial_path")
    result.update(status=path_status,
                  stages=records, recorded_work=charged, nominal_training_seconds=nominal,
                  requested_final_rung_reached=reached, final_horizon_reached=reached,
                  complete_selector_result=completed_selector,
                  final_hypothetical_candidates=sorted(previous_ids) if completed_selector else None,
                  last_paid_rung_by_candidate={cid: last_rung.get(cid) for cid in sorted(candidates)},
                  candidates_never_started=sorted(set(candidates) - set(last_rung)),
                  recorded_training_fraction_of_full_panel=None if not completed_selector or not actual["complete_recorded_training"]
                      or not charged["complete_recorded_training"] or full_training is None or full_training <= 0
                      or selected_training is None else selected_training / full_training)
    return result


def assess_trajectories(ledger, policy_paths):
    """Keep actual all-arm work fixed while replaying separately declared paths."""
    candidates, trials, events = _validate(ledger)
    _require(isinstance(policy_paths, list), "Policy paths must be a list")
    ids = [p.get("policy_id") if isinstance(p, dict) else None for p in policy_paths]
    _require(all(_text(cid) for cid in ids) and len(ids) == len(set(ids)), "Invalid or duplicate policy IDs")
    actual = _actual(ledger, candidates, trials, events)
    policies = [_policy(ledger, candidates, trials, path, actual) for path in policy_paths]
    return {"schema": "cog-shadow-trajectory-assessment-v1", "campaign_id": ledger["campaign_id"],
            "evidence_class": ledger["evidence_class"], "source_sha256": ledger["source_sha256"],
            "actual_all_arm": actual, "hypothetical_policies": policies,
            "actual_budget_is_reduced_by_virtual_policy": False, "mixed_hardware_seconds_are_compute_equivalent": False,
            "budget_credit_fraction": 0.0, "realized_savings_fraction": None,
            "complete_cost_accounting_requires_separate_resource_ledger": True,
            "upstream_provenance_independently_verified": False}


def from_walsh_archive(path, expected_sha256=PINNED_WALSH_SHA256):
    """Normalize the pinned 15-fit archived panel; never infer missing timings."""
    _require(expected_sha256 == PINNED_WALSH_SHA256, "Only the pinned historical Walsh archive is admitted by this adapter")
    raw = Path(path).read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == expected_sha256, "Historical archive digest mismatch")
    data = json.loads(raw)
    arms = sorted({r["arm"] for r in data["results"]})
    seeds = sorted({r["seed"] for r in data["results"]})
    _require(len(arms) == 5 and len(seeds) == 3 and len(data["results"]) == 15, "Unexpected archived cohort")
    trials = []
    indexed_fits = {(fit["arm"], fit["seed"]): fit for fit in data["results"]}
    replay_targets = 0
    for replay in data["replays"]:
        fit = indexed_fits[replay["arm"], replay["seed"]]
        observed = next(row for row in fit["observations"] if row["budget_seconds"] == replay["budget_seconds"])
        _require(replay["validation"]["targets"] == observed["validation"]["targets"], "Replay evaluation coverage mismatch")
        replay_targets += replay["validation"]["targets"]
    for fit in data["results"]:
        _require(fit["test_accessed"] is False and fit["status"] == "complete", "Protected or incomplete historical fit")
        eval_targets = fit["initial_validation"]["targets"]
        observations = []
        for row in fit["observations"]:
            eval_targets += row["validation"]["targets"]
            final = row["budget_seconds"] == 60
            observations.append({"rung": row["budget_seconds"], "training_seconds": row["training_seconds"],
                "training_targets": row["targets"], "evaluation_targets": eval_targets,
                "evaluation_seconds": fit["phase_seconds"]["evaluation_seconds"] if final else None,
                "checkpoint_seconds": fit["phase_seconds"]["checkpoint_seconds"] if final else None})
        trials.append({"config_id": fit["arm"], "seed": fit["seed"], "status": "complete",
                       "observations": observations, "local_fit_seconds": fit["end_to_end_seconds"],
                       "full_phase_seconds": fit["phase_seconds"],
                       "warmup_targets": sum(w["target_presentations"] for w in fit["warmups"])})
    ledger = {"schema": "cog-shadow-trajectories-v1", "campaign_id": "ARCHIVED-WALSH-EQUAL-TIME-001",
              "evidence_class": "archived_measured", "source_sha256": expected_sha256,
              "rung_unit": "nominal_training_seconds", "rungs": [15.0, 30.0, 60.0],
              "candidates": [{"config_id": arm, "required_seeds": seeds,
                               "hardware": data["environment"]["gpu"], "device_count": 1,
                               "target_unit": "utf8_byte_targets"} for arm in arms], "trials": trials,
              "shared_events": [{"event_id": "bootstrap", "seconds": data["bootstrap_seconds"],
                                  "scope": "Archived separate bootstrap duration; evaluation-target count not reported",
                                  "included_in_fit_totals": False, "evaluation_targets": None, "target_unit": "utf8_byte_targets"},
                                 {"event_id": "same_session_replay", "seconds": data["replay_summary"]["elapsed_seconds"],
                                  "scope": "Archived separate replay duration; additional evaluation", "included_in_fit_totals": False,
                                  "evaluation_targets": replay_targets, "target_unit": "utf8_byte_targets"}],
              "scope": "Archived local fit calls through checkpoint creation; excludes external persistence callback and idle pauses. One active Blackwell device per fit; allocation/billing unknown."}
    _validate(ledger)
    return ledger


def for_seed(ledger, seed):
    """Explicit single-seed retrospective view; omit job-shared events once.

    This is not a seed-based prospective split. Parent reports must retain the
    separate full all-seed actual panel, and must not add its shared job cost
    once per seed. Cohort decisions normally apply to every declared seed.
    """
    candidates, _, _ = _validate(ledger)
    _require(_integer(seed) and all(seed in c["required_seeds"] for c in candidates.values()),
             "Requested seed must exist in every candidate's declared inventory")
    result = deepcopy(ledger)
    result["campaign_id"] += f"--retrospective-seed-{seed}"
    for candidate in result["candidates"]:
        candidate["required_seeds"] = [seed]
    result["trials"] = [trial for trial in result["trials"] if trial["seed"] == seed]
    result["shared_events"] = []
    result["scope"] += " Explicit single-seed retrospective view; shared job events retained only in the full-panel ledger, not recharged here."
    _validate(result)
    return result


def synthetic_ledger():
    """Fictional five-arm/three-seed data solely for arithmetic contract tests."""
    candidates = [{"config_id": cid, "required_seeds": [11, 23, 41], "hardware": "SYNTHETIC_GPU",
                   "device_count": 1, "target_unit": "utf8_byte_targets"} for cid in ("a", "b", "c", "d", "e")]
    trials = []
    for c in candidates:
        for seed in c["required_seeds"]:
            observations = [{"rung": rung, "training_seconds": float(rung), "training_targets": rung * 100,
                             "evaluation_seconds": float(index + 1), "evaluation_targets": (index + 1) * 10,
                             "checkpoint_seconds": float(index + 1) / 10}
                            for index, rung in enumerate((15, 30, 60))]
            phases = {"setup_seconds": 2.0, "warmup_seconds": 1.0, "evaluation_seconds": 3.0,
                      "checkpoint_seconds": 0.3, "logging_seconds": 0.2}
            trials.append({"config_id": c["config_id"], "seed": seed, "status": "complete", "observations": observations,
                           "local_fit_seconds": 67.0, "full_phase_seconds": phases, "warmup_targets": 100})
    return {"schema": "cog-shadow-trajectories-v1", "campaign_id": "SYNTHETIC-TRAJECTORY-ARITHMETIC-NOT-A-MODEL-RUN",
            "evidence_class": "synthetic_fixture", "source_sha256": hashlib.sha256(b"SYNTHETIC-TRAJECTORIES").hexdigest(),
            "rung_unit": "nominal_training_seconds", "rungs": [15, 30, 60], "candidates": candidates, "trials": trials,
            "shared_events": [{"event_id": "SYNTHETIC-bootstrap", "seconds": 5.0,
                               "scope": "Fictional separate preparation", "included_in_fit_totals": False,
                               "evaluation_targets": 0, "target_unit": "utf8_byte_targets"}],
            "scope": "SYNTHETIC contract numbers only; not model times, costs or adequate exposure"}
