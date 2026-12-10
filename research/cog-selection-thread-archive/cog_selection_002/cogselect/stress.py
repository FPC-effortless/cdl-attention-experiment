"""Constructed counterexamples for delayed memory, not empirical COG evidence.

Identical observed prefixes can lead to incompatible future outcomes. The
fixtures exercise selector mechanics and make this nonidentifiability visible.
They estimate neither a failure probability nor actual resource savings.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from math import isfinite

from .policies import (
    PrefixPoint, diverse_select, extrapolate, prefix_select, protected_select,
    rank_scores,
)

ARMS = ("fast_a", "fast_b", "compact", "memory_a", "memory_b")
HORIZON = 60.0
QUALIFICATION = {"maximum_language_loss": 1.8, "minimum_memory_fraction": 0.9}


def synthetic_prefixes() -> dict[str, tuple[PrefixPoint, ...]]:
    """Return one fixed synthetic prefix shared by every hypothetical future."""
    fixtures = (
        ("fast_a", "dense", 2.00, 1.80),
        ("fast_b", "attention", 2.10, 1.85),
        ("compact", "compact", 2.20, 1.90),
        ("memory_a", "memory", 2.50, 2.35),
        ("memory_b", "memory", 2.60, 2.45),
    )
    return {
        arm: tuple(PrefixPoint(arm, family, t, t, int(t * 1000), loss)
                   for t, loss in ((15.0, early), (30.0, later)))
        for arm, family, early, later in fixtures
    }


def synthetic_futures() -> dict[str, dict]:
    """Deliberately invented endpoints; none was sampled from a fitted model."""
    common = {
        "fast_a": {"language_loss": 1.70, "memory_fraction": 0.20},
        "fast_b": {"language_loss": 1.72, "memory_fraction": 0.25},
        "compact": {"language_loss": 1.78, "memory_fraction": 0.30},
    }
    future_memory = {
        "late_joint_winner": (
            "The prefix-leading memory candidate becomes the language winner and meets the synthetic joint gate.",
            (1.60, .95), (1.75, .98)),
        "no_late_benefit": (
            "Neither memory candidate catches up; a third reserved finalist adds nominal cost without a quality benefit.",
            (2.25, .40), (2.30, .45)),
        "memory_only_benefit": (
            "Language-only selections have zero language regret but miss every candidate satisfying the memory gate.",
            (1.70, .95), (1.72, .98)),
        "winner_is_other_member_of_protected_family": (
            "The second-ranked member of the protected memory family wins; reserving one family representative still misses it.",
            (2.25, .40), (1.60, .98)),
    }
    return {
        name: {
            "description": description,
            "endpoints": {
                **{arm: dict(values) for arm, values in common.items()},
                "memory_a": {"language_loss": ma[0], "memory_fraction": ma[1]},
                "memory_b": {"language_loss": mb[0], "memory_fraction": mb[1]},
            },
        }
        for name, (description, ma, mb) in future_memory.items()
    }


def _schedule(selected: list[str], cutoff: float, first_survivors=None) -> dict:
    if len(set(selected)) != len(selected) or not selected or set(selected) - set(ARMS):
        raise ValueError("Invalid synthetic shortlist")
    stops = {arm: cutoff for arm in ARMS}
    if first_survivors is not None:
        if set(selected) - set(first_survivors):
            raise ValueError("A halving survivor must have reached the earlier rung")
        stops = {arm: (30.0 if arm in first_survivors else 15.0) for arm in ARMS}
    for arm in selected:
        stops[arm] = HORIZON
    nominal = sum(stops.values())
    return {
        "selected": list(selected),
        "shortlist_size": len(selected),
        "stop_budgets_seconds": stops,
        "all_five_candidates_charged": True,
        "nominal_training_seconds": nominal,
        "all_five_full_horizon_nominal_seconds": len(ARMS) * HORIZON,
        "nominal_training_fraction_reduction": 1.0 - nominal / (len(ARMS) * HORIZON),
        "actual_savings": None,
        "complete_cost": None,
        "cost_kind": "constructed nominal training-only arithmetic; not measured or predicted real cost",
        "first_rung_survivors": list(first_survivors) if first_survivors is not None else None,
    }


def freeze_synthetic_decisions(prefixes=None) -> dict[str, dict]:
    """Compute every choice without receiving any future label or memory gate."""
    prefixes = synthetic_prefixes() if prefixes is None else prefixes
    at15 = {arm: tuple(p for p in points if p.budget <= 15.0)
            for arm, points in prefixes.items()}
    at30 = {arm: tuple(p for p in points if p.budget <= 30.0)
            for arm, points in prefixes.items()}
    first_three = prefix_select(at15, 15.0, 3)
    second_two = prefix_select({a: at30[a] for a in first_three}, 30.0, 2)
    scores = {form: extrapolate(at30, 30.0, form=form)
              for form in ("log_time", "inverse_sqrt")}
    decisions = {
        "prefix_top2_at15": _schedule(prefix_select(at15, 15.0, 2), 15.0),
        "successive_halving_5_3_2": _schedule(second_two, 30.0, first_three),
        "log_extrapolation_top2_at30": _schedule(rank_scores(scores["log_time"], 2), 30.0),
        "inverse_sqrt_extrapolation_top2_at30": _schedule(rank_scores(scores["inverse_sqrt"], 2), 30.0),
        "diverse_top2_at15": _schedule(diverse_select(at15, 15.0, 2), 15.0),
        "diverse_top3_at15": _schedule(diverse_select(at15, 15.0, 3), 15.0),
        "protected_memory_top2_at15": _schedule(protected_select(at15, 15.0, 2, ("memory",)), 15.0),
        "protected_memory_top3_at15": _schedule(protected_select(at15, 15.0, 3, ("memory",)), 15.0),
    }
    for name, decision in decisions.items():
        decision["structural_families_retained"] = sorted({prefixes[a][-1].family for a in decision["selected"]})
        decision["selector_received_endpoint_labels"] = False
        decision["selector_received_qualification_outcomes"] = False
        if name.startswith("log_extrapolation"):
            decision["forecast"] = scores["log_time"]
        elif name.startswith("inverse_sqrt_extrapolation"):
            decision["forecast"] = scores["inverse_sqrt"]
    return decisions


def adjudicate_synthetic(decisions: dict[str, dict], endpoints: dict[str, dict]) -> dict:
    """Apply the declared synthetic gate only after decisions have been made."""
    if set(endpoints) != set(ARMS):
        raise ValueError("Every synthetic endpoint is required")
    for row in endpoints.values():
        if set(row) != {"language_loss", "memory_fraction"}:
            raise ValueError("Unexpected synthetic endpoint field")
        if any(type(value) not in (int, float) or not isfinite(value) for value in row.values()):
            raise ValueError("Nonfinite synthetic endpoint")
        if row["language_loss"] < 0 or not 0 <= row["memory_fraction"] <= 1:
            raise ValueError("Invalid synthetic outcome range")
    qualified = {
        arm for arm, values in endpoints.items()
        if values["language_loss"] <= QUALIFICATION["maximum_language_loss"]
        and values["memory_fraction"] >= QUALIFICATION["minimum_memory_fraction"]
    }
    oracle_loss = min(v["language_loss"] for v in endpoints.values())
    oracle_memory = max(v["memory_fraction"] for v in endpoints.values())
    result = {}
    for name, decision in decisions.items():
        chosen = decision["selected"]
        if not chosen or len(set(chosen)) != len(chosen) or set(chosen) - set(endpoints):
            raise ValueError("Invalid frozen synthetic decision")
        available_qualified = sorted(qualified.intersection(chosen))
        best_language = min(endpoints[a]["language_loss"] for a in chosen)
        result[name] = {
            "frozen_selected": list(chosen),
            "language_regret": max(0.0, best_language - oracle_loss),
            "memory_diagnostic_regret": max(0.0, oracle_memory - max(endpoints[a]["memory_fraction"] for a in chosen)),
            "retained_language_winner": best_language == oracle_loss,
            "qualified_candidates_in_universe": sorted(qualified),
            "retained_qualified_candidates": available_qualified,
            "lost_all_qualified_candidates": bool(qualified and not available_qualified) if qualified else None,
            "null_loss_indicator_reason": None if qualified else "No candidate passes the declared synthetic joint gate",
        }
    return result


def run_stress() -> dict:
    prefixes = synthetic_prefixes()
    views = {a: [asdict(p) for p in points] for a, points in prefixes.items()}
    digest = hashlib.sha256(json.dumps(views, sort_keys=True, allow_nan=False).encode()).hexdigest()
    decisions = freeze_synthetic_decisions(prefixes)
    scenarios = {
        name: {
            **future,
            "shared_observed_prefix_sha256": digest,
            "adjudication": adjudicate_synthetic(decisions, future["endpoints"]),
        }
        for name, future in synthetic_futures().items()
    }
    return {
        "schema": "cog-selection-synthetic-delayed-memory-stress-v1",
        "evidence_kind": "constructed adversarial scenarios; no empirical architecture outcome",
        "new_model_training_executed": False,
        "measured_savings": None,
        "empirical_false_elimination_rate": None,
        "scenario_frequencies_are_probabilities": False,
        "qualification": {**QUALIFICATION, "origin": "explicit arbitrary stress-fixture thresholds, not qualified real-model requirements"},
        "shared_prefixes": views,
        "prefix_memory_diagnostics": {
            a: {"15": .05 if p[-1].family == "memory" else .15,
                "30": .10 if p[-1].family == "memory" else .20}
            for a, p in prefixes.items()
        },
        "prefix_memory_diagnostics_role": "constructed context only; not passed to these selectors",
        "frozen_decisions": decisions,
        "scenarios": scenarios,
        "interpretation": [
            "Identical observed prefixes support incompatible futures; prefix-only rules cannot identify which future will occur without an additional assumption.",
            "Reserving a memory lineage can preserve a delayed competent candidate, but generic diversity may omit it when slots are fewer than structural groups.",
            "A single reserved representative does not protect an eventual winner within that same lineage.",
            "The memory-only scenario gives zero language regret to a policy that still loses every jointly qualified candidate.",
            "The no-benefit scenario makes the third finalist cost 45 additional nominal training seconds versus two, without improving endpoint quality.",
            "Nominal reductions omit real setup, evaluation, persistence, failure, selector, confirmation and allocation costs; they are not actual savings.",
        ],
    }

