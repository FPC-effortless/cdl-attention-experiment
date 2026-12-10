"""Offline, separate Walsh continuation replay with matched resource accounting."""
from __future__ import annotations

import itertools
from statistics import mean

from .accounting import replay_cost
from .policies import PrefixPoint, diverse_select, extrapolate, prefix_select, protected_select, rank_scores

ARMS = ("native", "walsh", "band", "dense_small", "transformer")
SEEDS = (17, 29, 43)
FAMILIES = {"native": "native_recurrent", "walsh": "structured_recurrent",
            "band": "structured_recurrent", "dense_small": "dense_recurrent",
            "transformer": "attention"}
POLICIES = (
    "all_full", "random_prerun_2", "random_prefix15_2", "prefix15_1", "prefix15_2", "prefix30_2",
    "successive_halving_5_3_2", "aggressive_halving_5_2_1", "extrapolate_log_30_2",
    "extrapolate_inverse_sqrt_30_2", "extrapolate_inverse_time_30_2",
    "diverse15_2", "diverse15_3", "protect_native_structured_attention15_3",
)


def prefix_view(seed_rows: dict, cutoff: float, arms=None) -> dict[str, tuple[PrefixPoint, ...]]:
    if cutoff not in (15.0, 30.0):
        raise ValueError("Only archived preterminal observations can be requested")
    chosen = tuple(arms if arms is not None else ARMS)
    if len(set(chosen)) != len(chosen) or not set(chosen) <= set(seed_rows):
        raise ValueError("Invalid candidate identities")
    return {a: tuple(PrefixPoint(a, FAMILIES[a], o["budget_seconds"], o["training_seconds"],
                                o["targets"], o["validation"]["bpb"])
                     for o in seed_rows[a]["observations"] if o["budget_seconds"] <= cutoff)
            for a in chosen}


def _schedule(finalists, budgets, stages, probability=1.0, predictions=None):
    if not finalists or len(set(finalists)) != len(finalists) or set(budgets) != set(ARMS):
        raise ValueError("Invalid continuation schedule")
    if set(finalists) != {a for a, b in budgets.items() if b == 60}:
        raise ValueError("Every finalist must be paid to the terminal horizon")
    return {"finalists": list(finalists), "last_budget": budgets.copy(), "stages": stages,
            "probability": probability, "predicted_endpoint_bpb": predictions}


def make_schedules(seed_rows: dict, policy: str) -> list[dict]:
    """Choose using only permitted prefixes, returning an exact policy distribution.

    No endpoint loss is read here. The source loader checks the endpoint's
    scientific identity, but scoring and policy choice remain distinct.
    """
    if policy not in POLICIES or set(seed_rows) != set(ARMS):
        raise ValueError("Unknown policy or incomplete cohort")
    if policy == "all_full":
        return [_schedule(ARMS, dict.fromkeys(ARMS, 60.0), [])]
    if policy.startswith("random_"):
        prefix = 15.0 if policy == "random_prefix15_2" else 0.0
        subsets = list(itertools.combinations(ARMS, 2))
        return [_schedule(s, {a: 60.0 if a in s else prefix for a in ARMS},
                          [{"cutoff": prefix, "observed_arms": list(ARMS) if prefix else [],
                            "survivors": list(s), "rule": "uniform unordered pair"}], 1.0 / len(subsets))
                for s in subsets]
    if policy in ("successive_halving_5_3_2", "aggressive_halving_5_2_1"):
        sizes = (3, 2) if policy == "successive_halving_5_3_2" else (2, 1)
        first = prefix_select(prefix_view(seed_rows, 15), 15, sizes[0])
        final = prefix_select(prefix_view(seed_rows, 30, first), 30, sizes[1])
        budgets = {a: 60.0 if a in final else 30.0 if a in first else 15.0 for a in ARMS}
        return [_schedule(final, budgets, [
            {"cutoff": 15, "observed_arms": list(ARMS), "survivors": first},
            {"cutoff": 30, "observed_arms": first, "survivors": final}])]
    cutoff = 30.0 if policy.startswith("extrapolate_") or policy == "prefix30_2" else 15.0
    k = 1 if policy == "prefix15_1" else 3 if policy.endswith("_3") else 2
    histories = prefix_view(seed_rows, cutoff)
    predictions = None
    if policy.startswith("extrapolate_"):
        form = {"extrapolate_log_30_2": "log_time", "extrapolate_inverse_sqrt_30_2": "inverse_sqrt",
                "extrapolate_inverse_time_30_2": "inverse_time"}[policy]
        predictions = extrapolate(histories, cutoff, form=form)
        final = rank_scores(predictions, k)
    elif policy.startswith("diverse"):
        final = diverse_select(histories, cutoff, k)
    elif policy.startswith("protect_"):
        final = protected_select(histories, cutoff, k,
                                 ("native_recurrent", "structured_recurrent", "attention"))
    else:
        final = prefix_select(histories, cutoff, k)
    budgets = {a: 60.0 if a in final else cutoff for a in ARMS}
    return [_schedule(final, budgets, [{"cutoff": cutoff, "observed_arms": list(ARMS),
                                       "survivors": final}], predictions=predictions)]


def adjudicate_schedule(seed_rows: dict, schedule: dict) -> dict:
    terminal = {a: r["observations"][-1]["validation"]["bpb"] for a, r in seed_rows.items()}
    oracle = min(terminal.values())
    selected = schedule["finalists"]
    best = min(selected, key=lambda a: (terminal[a], a))
    winners = [a for a, v in terminal.items() if v == oracle]
    forecasts = schedule["predicted_endpoint_bpb"]
    return {"schedule": schedule, "endpoint_language_finalist": best,
            "endpoint_language_bpb": terminal[best], "language_regret_bpb": terminal[best] - oracle,
            "retains_language_winner": bool(set(winners) & set(selected)), "endpoint_winners": winners,
            "family_coverage": sorted({FAMILIES[a] for a in selected}),
            "native_retained": "native" in selected,
            "cognitive_quality": None, "joint_qualified_model_retained": None,
            "forecast_absolute_errors_bpb": None if forecasts is None else
                {a: abs(v - terminal[a]) for a, v in forecasts.items()},
            "resources": replay_cost(seed_rows, schedule["last_budget"])}


def run_continuation(data: dict) -> dict:
    per_seed = []
    for seed in SEEDS:
        rows = {r["arm"]: r for r in data["results"] if r["seed"] == seed}
        for policy in POLICIES:
            schedules = make_schedules(rows, policy)
            variants = [adjudicate_schedule(rows, s) for s in schedules]
            if abs(sum(v["schedule"]["probability"] for v in variants) - 1) > 1e-12:
                raise ValueError("Invalid exact policy probabilities")
            per_seed.append({"seed": seed, "policy": policy, "variants": variants})
    summaries = []
    resource_fields = ("nominal_training_seconds", "recorded_prefix_training_seconds_sum",
                       "step_boundary_overshoot_seconds_included", "training_target_presentations",
                       "validation_target_presentations", "warmup_target_presentations_not_scientific_exposure",
                       "recorded_endpoint_snapshots_visited", "started_candidates")
    for policy in POLICIES:
        records = [r for r in per_seed if r["policy"] == policy]
        def avg(getter):
            return mean(sum(v["schedule"]["probability"] * getter(v) for v in r["variants"]) for r in records)
        nominal = avg(lambda v: v["resources"]["nominal_training_seconds"])
        forecasts = [e for r in records for v in r["variants"]
                     for e in (v["forecast_absolute_errors_bpb"] or {}).values()]
        summaries.append({"policy": policy, "seed_count": len(records),
                          "mean_language_regret_bpb": avg(lambda v: v["language_regret_bpb"]),
                          "probability_retaining_endpoint_winner": avg(lambda v: v["retains_language_winner"]),
                          "probability_retaining_native": avg(lambda v: v["native_retained"]),
                          "mean_finalists": avg(lambda v: len(v["schedule"]["finalists"])),
                          "mean_structural_families_retained": avg(lambda v: len(v["family_coverage"])),
                          "mean_resources": {k: avg(lambda v, k=k: v["resources"][k]) for k in resource_fields},
                          "mean_local_analogue_seconds_interval": [avg(lambda v, i=i: v["resources"]["local_analogue_seconds_interval"][i]) for i in (0, 1)],
                          "nominal_training_fraction_reduction": 1 - nominal / 300,
                          "mean_forecast_absolute_error_bpb": mean(forecasts) if forecasts else None,
                          "realized_savings": None, "competent_memory_selection": None})
    return {"study": "COG-SELECTION-002", "analysis": "Retrospective separate Walsh continuation cohort",
            "not_prospective_preregistration": True, "new_training_executed": False,
            "structural_family_map": FAMILIES, "per_seed": per_seed, "summaries": summaries,
            "limitations": ["Only three paired seeds from one tiny 60-second campaign",
                "No Walsh cognitive outcomes or adequately trained terminal capabilities available",
                "Static SEARCH-002 ridge is not transferred to this incompatible training regime",
                "Two prefix points cannot identify a flexible three-parameter learning curve",
                "Extrapolation errors adjudicated after decisions are not policy-tuned or confidence bounds",
                "Every historical fit already finished; all schedule resources are counterfactual",
                "Diversity covers specified structures, not proven memory competence"]}
