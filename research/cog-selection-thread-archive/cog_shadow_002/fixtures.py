"""Synthetic contract fixtures only. These are not model results or budgets."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone


def fixture_plan():
    from shadow import digest
    gates = [
        {"metric": "language_bpb", "kind": "language", "direction": "minimize", "threshold": 3.0, "unit": "bits_per_byte"},
        {"metric": "four_paired", "kind": "memory", "direction": "maximize", "threshold": 0.9, "unit": "fraction"},
        {"metric": "eight_paired", "kind": "memory", "direction": "maximize", "threshold": 0.9, "unit": "fraction"},
        {"metric": "revision", "kind": "memory", "direction": "maximize", "threshold": 0.9, "unit": "fraction"},
    ]
    return {
        "schema": "cog-shadow-plan-v1",
        "campaign_id": "SYNTHETIC-CONTRACT-FIXTURE-NOT-A-MODEL-RUN",
        "execution_mode": "shadow",
        "ridge_effect": "priority_only",
        "early_stop_enabled": False,
        "cancel_candidate_enabled": False,
        "reduce_training_allocation_enabled": False,
        "automatic_live_pruning_enable": False,
        "budget_credit_fraction": 0.0,
        "training_started": False,
        "shortlist_size": 2,
        "random_seed": 20261210,
        "adequate_training_rationale": "Synthetic contract fixture. The small counters below are not an adequate real training prescription.",
        "split_role": "qualification_development",
        "protected_test_accessed": False,
        "provenance": {
            "source_manifest_sha256": digest("synthetic source inventory"),
            "data_manifest_sha256": digest("synthetic data-role inventory"),
            "selector_manifest_sha256": digest("synthetic fixed ranker receipt"),
            "gate_manifest_sha256": digest(gates),
            "coefficient_sha256": digest("synthetic coefficients"),
            "scaler_sha256": digest("synthetic scaler"),
        },
        "candidates": [
            {"config_id": cid, "seeds": [11, 23, 41],
             "required_exposure": {"training_targets": 1000, "memory_examples": 100},
             "source_sha256": digest("fixture source " + cid),
             "recipe_sha256": digest("fixture recipe " + cid)}
            for cid in ("fast_language", "weak_memory", "joint_candidate")
        ],
        "gates": gates,
    }


def fixture_endpoints(plan, receipt, *, memory_competence=True):
    sealed = datetime.fromisoformat(receipt["created_at_utc"].replace("Z", "+00:00"))
    start = sealed + timedelta(seconds=1)
    finish = start + timedelta(hours=1)
    rows = []
    for cfg in plan["candidates"]:
        for seed in cfg["seeds"]:
            good = memory_competence and cfg["config_id"] == "joint_candidate"
            scores = {"language_bpb": 2.8 if good else 2.0,
                      "four_paired": 0.95 if good else 0.0,
                      "eight_paired": 0.95 if good else 0.0,
                      "revision": 0.95 if good else 0.0}
            rows.append({"config_id": cfg["config_id"], "seed": seed,
                         "status": "complete", "role": "qualification_development", "protected": False,
                         "source_sha256": cfg["source_sha256"], "recipe_sha256": cfg["recipe_sha256"],
                         "data_manifest_sha256": plan["provenance"]["data_manifest_sha256"],
                         "training_targets": cfg["required_exposure"]["training_targets"],
                         "memory_examples": cfg["required_exposure"]["memory_examples"],
                         "metrics": scores, "training_started_at_utc": start.isoformat(),
                         "recorded_at_utc": finish.isoformat()})
    return rows


FIXTURE_RIDGE_ORDER = ["fast_language", "weak_memory", "joint_candidate"]
