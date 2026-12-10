"""Historical resource reconciliation and explicitly conditional replay costs."""
from __future__ import annotations

from math import isfinite
from statistics import mean

PHASES = ("setup_seconds", "warmup_seconds", "evaluation_seconds", "checkpoint_seconds", "logging_seconds")
REQUIRED_COST_CATEGORIES = (
    "evidence_acquisition", "policy_development", "selector_fit", "selector_inference",
    "engineering_qualification", "data_preparation", "setup_compile", "warmup",
    "prefix_training", "continuation_training", "validation", "checkpoint_io",
    "failed_attempts_and_restarts", "scheduler_and_allocated_idle", "storage_and_transfer",
    "independent_confirmation",
)


def nonnegative(value, name):
    if type(value) not in (int, float) or not isfinite(value) or value < 0:
        raise ValueError(f"Invalid nonnegative finite quantity: {name}")
    return float(value)


def complete_bill(items: list[dict]) -> dict:
    """Never present a partial bill as a complete total; currency is explicit.

    One record per category; categories aggregate receipts outside this helper.
    A zero must be measured or explicitly not applicable, not missing data.
    """
    found, known = {}, 0.0
    for item in items:
        category = item["category"]
        if category not in REQUIRED_COST_CATEGORIES or category in found:
            raise ValueError("Unknown or duplicate accounting category")
        if item.get("currency") != "USD":
            raise ValueError("Convert currency with a pinned rate before summing")
        status = item.get("status")
        if status not in {"measured", "unknown", "not_applicable", "scenario"}:
            raise ValueError("Unknown accounting evidence status")
        value = item.get("amount")
        if status == "unknown":
            if value is not None:
                raise ValueError("Unknown expense must remain null")
        else:
            if status == "measured" and (not isinstance(item.get("receipt"), str) or not item["receipt"].strip()
                                         or not isinstance(item.get("scope"), str) or not item["scope"].strip()):
                raise ValueError("Measured expenses require a receipt reference and scope")
            if status == "not_applicable" and (not isinstance(item.get("reason"), str) or not item["reason"].strip()):
                raise ValueError("Not-applicable expenses require a stated reason")
            if status == "scenario" and (not isinstance(item.get("assumptions"), str) or not item["assumptions"].strip()):
                raise ValueError("Scenario expenses require explicit assumptions")
            known += nonnegative(value, category)
            if status == "not_applicable" and value != 0:
                raise ValueError("Not-applicable expense must be zero")
        found[category] = item
    missing = [c for c in REQUIRED_COST_CATEGORIES if c not in found or found[c]["amount"] is None]
    scenario = any(x["status"] == "scenario" for x in items)
    return {"currency": "USD", "known_subtotal": known, "missing_categories": missing,
            "total": None if missing else known,
            "complete": not missing, "all_amounts_declared_measured_or_not_applicable": not missing and not scenario,
            "receipt_contents_independently_verified": False,
            "contains_scenario_assumptions": scenario}


def bill_template() -> list[dict]:
    return [{"category": c, "currency": "USD", "amount": None, "status": "unknown",
             "receipt": None, "allocated_gpu_seconds": None, "cpu_core_seconds": None,
             "flops": None, "energy_joules": None, "scope": "Must be completed prospectively"}
            for c in REQUIRED_COST_CATEGORIES]


def historical_ledger(data: dict) -> dict:
    rows = data["results"]
    train = sum(nonnegative(r["training_seconds"], "training") for r in rows)
    phases = {p: sum(nonnegative(r["phase_seconds"][p], p) for r in rows) for p in PHASES}
    wall = sum(nonnegative(r["end_to_end_seconds"], "local wall") for r in rows)
    residuals = []
    for r in rows:
        rem = r["end_to_end_seconds"] - r["training_seconds"] - sum(r["phase_seconds"].values())
        if rem < -1e-7:
            raise ValueError("Historical local phases exceed local wall time")
        residuals.append(max(0.0, rem))
    bootstrap = nonnegative(data["bootstrap_seconds"], "bootstrap")
    replay = nonnegative(data["replay_summary"]["elapsed_seconds"], "replay")
    evaluation_targets = sum(r["initial_validation"]["targets"] +
                             sum(o["validation"]["targets"] for o in r["observations"]) for r in rows)
    warmup_targets = sum(w["target_presentations"] for r in rows for w in r["warmups"])
    return {
        "kind": "Measured archived complete-panel quantities, not selector execution",
        "completed_fits": len(rows), "training_loop_seconds": train,
        "training_loop_device_hours_one_gpu_per_fit": train / 3600,
        "phase_seconds": phases, "local_unclassified_residual_seconds": sum(residuals),
        "local_fit_wall_seconds": wall,
        "reconciliation_error_seconds": wall - train - sum(phases.values()) - sum(residuals),
        "bootstrap_seconds_separate": bootstrap, "same_session_replay_seconds_separate": replay,
        "sum_of_reported_local_bootstrap_replay_durations_seconds": wall + bootstrap + replay,
        "duration_sum_is_end_to_end_wall": False,
        "training_target_presentations": sum(r["targets"] for r in rows),
        "warmup_target_presentations_not_scientific_exposure": warmup_targets,
        "validation_target_presentations_in_fit": evaluation_targets,
        "validation_target_presentations_in_replay": _replay_targets(data),
        "bundle_bytes_total": sum(b["bytes"] for b in data["bundles"]),
        "peak_training_allocated_bytes_max_fit": max(r["peak_training_allocated_bytes"] for r in rows),
        "training_flops": None, "energy_joules": None, "billed_gpu_hours": None, "total_cost_usd": None,
        "unknown_cost_components": ["complete SEARCH-002 evidence-acquisition history",
            "all engineering qualification elapsed time", "failed/preliminary attempts outside this panel",
            "paid allocation and idle periods", "external persistence and export",
            "independent external confirmation", "training FLOPs", "integrated energy"],
        "notes": ["One instantaneous device power reading is not an energy measurement.",
                  "Warmup updates were restored and did not advance the scientific sampler.",
                  "Summed local durations do not give elapsed makespan or a provider invoice.",
                  "No summation of local wall plus its component phase times: that would double count."],
    }


def replay_cost(seed_rows: dict[str, dict], last_budget: dict[str, float]) -> dict:
    """Sum cumulative recorded resource usage once per fit.

    Does not prorate measured full-run overhead. A hypothetical stopped fit
    has an explicitly conditional analogue interval; actual future complete
    overhead and actual savings are unknown and have no finite upper bound.
    """
    if set(seed_rows) != set(last_budget):
        raise ValueError("All candidates need an accounting entry")
    nominal = actual = lower = upper = 0.0
    targets = eval_targets = warmup_targets = snapshots = started = 0
    arm_rows = []
    for arm, r in seed_rows.items():
        budget = last_budget[arm]
        if budget not in (0.0, 15.0, 30.0, 60.0):
            raise ValueError("Unsupported archived cutoff")
        if budget == 0:
            arm_rows.append({"arm": arm, "last_budget": 0, "training_seconds": 0, "targets": 0})
            continue
        started += 1
        obs = next(o for o in r["observations"] if o["budget_seconds"] == budget)
        training = nonnegative(obs["training_seconds"], "recorded training")
        overhead = r["end_to_end_seconds"] - r["training_seconds"]
        fixed = r["phase_seconds"]["setup_seconds"] + r["phase_seconds"]["warmup_seconds"]
        if overhead + 1e-7 < fixed:
            raise ValueError("Inconsistent phase accounting")
        nominal += budget
        actual += training
        targets += obs["targets"]
        warmup_targets += sum(w["target_presentations"] for w in r["warmups"])
        visited = [o for o in r["observations"] if o["budget_seconds"] <= budget]
        snapshots += len(visited)
        eval_targets += r["initial_validation"]["targets"] + sum(o["validation"]["targets"] for o in visited)
        lo = r["end_to_end_seconds"] if budget == 60 else training + fixed
        hi = r["end_to_end_seconds"] if budget == 60 else training + overhead
        lower += lo
        upper += hi
        arm_rows.append({"arm": arm, "last_budget": budget, "training_seconds": training,
                         "targets": obs["targets"], "step": obs["step"],
                         "local_analogue_seconds_lower": lo, "local_analogue_seconds_upper": hi})
    full_training = sum(r["training_seconds"] for r in seed_rows.values())
    full_wall = sum(r["end_to_end_seconds"] for r in seed_rows.values())
    return {
        "kind": "Retrospective resource replay; candidate execution was not performed",
        "nominal_training_seconds": nominal, "nominal_all_candidates_seconds": 60.0 * len(seed_rows),
        "nominal_training_fraction_reduction": 1 - nominal / (60.0 * len(seed_rows)),
        "recorded_prefix_training_seconds_sum": actual,
        "recorded_full_panel_training_seconds": full_training,
        "conditional_training_fraction_reduction": 1 - actual / full_training,
        "step_boundary_overshoot_seconds_included": actual - nominal,
        "training_target_presentations": targets,
        "warmup_target_presentations_not_scientific_exposure": warmup_targets,
        "validation_target_presentations": eval_targets,
        "recorded_endpoint_snapshots_visited": snapshots, "started_candidates": started,
        "local_analogue_seconds_interval": [lower, upper],
        "archived_full_local_fit_wall_seconds": full_wall,
        "local_interval_assumptions": ["Preserve the archived uninterrupted training trajectory and evaluation schedule",
            "No additional stop/resume overhead; startup and warmup equal archived values",
            "Stopped-run retained overhead lies between startup+warmup and full-run nontraining overhead"],
        "local_interval_is_bound_on_future_cost": False,
        "additional_selector_restart_scheduling_persistence_confirmation_cost": None,
        "future_complete_cost_upper_bound": None, "realized_savings": None,
        "training_flops": None, "energy_joules": None, "cost_usd": None,
        "per_arm": arm_rows,
    }


def _replay_targets(data):
    """Replays carry endpoint IDs; count only actual archived replay records."""
    fits = {(r["arm"], r["seed"]): r for r in data["results"]}
    total = 0
    for replay in data["replays"]:
        row = fits[(replay["arm"], replay["seed"])]
        obs = next(o for o in row["observations"] if o["budget_seconds"] == replay["budget_seconds"])
        actual = replay["validation"]["targets"]
        if type(actual) is not int or actual != obs["validation"]["targets"]:
            raise ValueError("Incomplete replay evaluation coverage")
        total += actual
    return total


def schedule_sensitivity(n=5, k=2, fractions=(0.1, 0.25, 0.5, 0.75), overheads=(0.0, 0.05, 0.15, 0.30),
                         common_overhead_fraction=0.0) -> list[dict]:
    """Algebraic scenarios, never empirical predictions.

    All inputs use full TRAINING-only cost as the unit. If common overhead c is
    shared, the complete baseline is 1+c and the policy is training_fraction+c+h.
    Common overhead cancels the absolute difference, not its percent denominator.
    """
    if not 1 <= k <= n:
        raise ValueError("Invalid candidate budget")
    nonnegative(common_overhead_fraction, "common overhead fraction")
    result = []
    for f in fractions:
        if not 0 <= f <= 1:
            raise ValueError("Invalid prefix fraction")
        training_fraction = f + (k / n) * (1 - f)
        for h in overheads:
            nonnegative(h, "extra overhead fraction")
            result.append({"n": n, "k": k, "prefix_fraction": f,
                           "extra_cost_fraction_of_full_training_baseline": h,
                           "common_cost_fraction_of_full_training_baseline": common_overhead_fraction,
                           "schedule_training_fraction": training_fraction,
                           "scenario_total_fraction": (training_fraction + common_overhead_fraction + h) / (1 + common_overhead_fraction),
                           "scenario_reduction_fraction": (1 - training_fraction - h) / (1 + common_overhead_fraction),
                           "evidence_status": "algebraic_assumption_not_measured"})
    return result


def scaling_scenarios() -> dict:
    rows = []
    for n in (100_000_000, 300_000_000, 500_000_000, 1_000_000_000, 2_000_000_000):
        for ratio in (20, 50, 100):
            tokens = ratio * n
            proxy = 6 * n * tokens
            rows.append({"parameters": n, "assumed_subword_tokens_per_parameter": ratio,
                         "assumed_training_tokens": tokens, "dense_transformer_proxy_flops": proxy,
                         "ratio_to_100M_at_same_tokens_per_parameter": (n / 100_000_000) ** 2,
                         "hypothetical_aggregate_sustained_flops_per_second": 100e12,
                         "proxy_elapsed_hours_at_hypothetical_100_TF_s": proxy / 100e12 / 3600,
                         "measured_COG_flops": None, "measured_COG_training_hours": None,
                         "measured_COG_training_dollars": None})
    return {"status": "Planning sensitivity only: 6ND proxy and D/N are not COG scaling laws",
            "token_warning": "Subword token scenarios must not be equated with archived UTF-8 byte targets",
            "cost_conversion": "D / measured_target_throughput * GPU_count * actual_hourly_rate / 3600 + complete overhead",
            "rows": rows, "schedule_sensitivity": schedule_sensitivity()}
