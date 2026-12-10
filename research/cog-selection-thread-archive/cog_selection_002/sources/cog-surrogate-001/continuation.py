"""Reconstructed, fixed prefix-loss diagnostic on pinned Walsh 002 evidence.

The production entry point verifies the exact historical receipt before parsing.
No original model is executed; observed endpoint values adjudicate prefix-only
choices. Historical results were known: this is not a prospective experiment.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
REPO = "FPC-effortless/cdl-attention-experiment"
COMMIT = "479c4f5a46399a7bbc02505a9806755326b63b4c"
RAW_SHA256 = "aad46aa9a1c6fba06e74f7b4e560c9b9e496a0def4fa44bab1263fed7c920699"
MODEL_COMMIT = "b5bd460557a90f577e7da2d42071e74a27303d14"
RUNNER_COMMIT = "be6a4f10661b746c613df68a64f57fcf26e5eeee"
PROTOCOL_SHA256 = "7e6d2e3f7e73c097a29c6d7d18f3470313c489c11e1692d4d0706518b1b1e676"
MODEL_MANIFEST_SHA256 = "7a1d6d3cd68106262997468f7ba7aa93f79f6731d60aaa8da5adc74b446b5a54"
ARMS = ("native", "walsh", "band", "dense_small", "transformer")
SEEDS = (17, 29, 43)
PREFIXES = (15.0, 30.0)
ENDPOINT = 60.0
VALIDATION_TARGETS = 1148007
SOURCE_PINS = {
    "PROTOCOL.md": "379e283d53a3df7855063f3e8f4fad4f6a09a36f181f2fe83670eca7de66e6d4",
    "EQUAL_COMPUTE_PROTOCOL.md": PROTOCOL_SHA256,
    "SOURCE_MANIFEST.json": MODEL_MANIFEST_SHA256,
    "gpu_equal_time.json": RAW_SHA256,
    "gpu_stage64.json": "13abbd0ae2e703358a6c3d2e48ec9efc5e034e8193bbaf851b3fa8ebe9e6bea8",
}
RECIPE = {
    "band": 17, "batch": 32, "betas": [0.9, 0.95], "device": "cuda",
    "endpoints": [15.0, 30.0, 60.0], "final_lr_fraction": 0.1,
    "lr": 0.0003, "max_steps": 100000, "precision": "fp32", "seq": 1024,
    "threads": 2, "total_seconds": 60.0, "warmup_floor": 0.01,
    "warmup_fraction": 0.1, "warmup_updates": 2, "weight_decay": 0.1,
}
DATASET = {
    "dataset": "Salesforce/wikitext", "config": "wikitext-103-raw-v1",
    "revision": "b08601e04326c79dfdd32d625aee71d232d685c3",
    "encoding": "UTF-8 row + newline; continuous split stream", "evidence_kind": "real_text",
    "splits": {
        "train": {"bytes": 541096899, "sha256": "41804ed6e092c369f049a4a29114eea709e848b076cbb716d7a14e6945c336c1"},
        "validation": {"bytes": 1148008, "sha256": "a42356f6a8ff1d25daf25ec9db49e10a537c265581b61c74604bb63231dee719"},
    },
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value, name, minimum=0.0):
    require(type(value) in (int, float) and math.isfinite(value) and value >= minimum,
            f"invalid finite nonnegative {name}")
    return float(value)


def validate_payload(data):
    """Validate the scientific contract; exact-byte admission is separate."""
    require(data.get("schema") == "cog-equal-time-gpu-panel-v1", "wrong panel schema")
    require(data.get("runner_commit") == RUNNER_COMMIT and data.get("core_commit") == MODEL_COMMIT,
            "source commit drift")
    require(data.get("protocol_sha256") == PROTOCOL_SHA256, "protocol drift")
    require(data.get("completed_fits") == 15 and data.get("expected_fits") == 15
            and data.get("failures") == [], "incomplete panel")
    records = data.get("results")
    require(isinstance(records, list) and len(records) == 15, "expected fifteen fits")
    found, lookup = set(), {}
    for row in records:
        arm, seed = row.get("arm"), row.get("seed")
        require(arm in ARMS and type(seed) is int and seed in SEEDS, "unknown arm or seed")
        require((arm, seed) not in found, "duplicate arm/seed")
        found.add((arm, seed))
        require(row.get("status") == "complete" and row.get("evidence_kind") == "real_text",
                "fit is not complete real-text evidence")
        require(row.get("test_accessed") is False, "protected TEST access or missing role")
        config = row.get("config")
        require(config == {**RECIPE, "arm": arm, "seed": seed}, "training recipe drift")
        require(row.get("dataset") == DATASET, "dataset or split drift")
        source = row.get("sources", {})
        require(source.get("model_commit") == MODEL_COMMIT
                and source.get("model_manifest_sha256") == MODEL_MANIFEST_SHA256
                and source.get("protocol_sha256") == PROTOCOL_SHA256
                and source.get("equal_compute_sha256") == "2eee44f09aee9d41cd90d728ed6b315f85f26ba8f090c1cd96183c373e108345",
                "fit source drift")
        identity = row.get("identity", {})
        require(all(identity.get(key) == row.get(key) for key in ("config", "dataset", "sources", "environment")),
                "identity disagrees with fit")
        ident_bytes = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
        require(hashlib.sha256(ident_bytes).hexdigest() == row.get("identity_sha256"), "identity digest mismatch")
        observations = row.get("observations")
        require(isinstance(observations, list) and len(observations) == 3, "missing or extra endpoint")
        require([o.get("budget_seconds") for o in observations] == [15.0, 30.0, 60.0],
                "endpoint order or budget drift")
        previous_step = 0
        for observation in observations:
            budget = observation["budget_seconds"]
            actual = number(observation.get("training_seconds"), "training time")
            start = number(observation.get("last_update_started_seconds"), "last-update start")
            dt = number(observation.get("last_update_seconds"), "last-update duration")
            overshoot = number(observation.get("overshoot_seconds"), "overshoot")
            require(start < budget <= actual and dt > 0, "endpoint does not cross budget")
            require(math.isclose(actual - start, dt, rel_tol=0, abs_tol=1e-8)
                    and math.isclose(actual - budget, overshoot, rel_tol=0, abs_tol=1e-8),
                    "inconsistent endpoint timing")
            step = observation.get("step")
            require(type(step) is int and previous_step < step < RECIPE["max_steps"], "invalid update progression")
            require(observation.get("targets") == step * RECIPE["batch"] * RECIPE["seq"], "target count drift")
            previous_step = step
            validation = observation.get("validation", {})
            require(validation.get("targets") == VALIDATION_TARGETS, "incomplete validation coverage")
            number(validation.get("bpb"), "development BPB")
        require(row.get("step") == observations[-1]["step"]
                and row.get("targets") == observations[-1]["targets"]
                and row.get("training_seconds") == observations[-1]["training_seconds"],
                "terminal record does not match endpoint")
        lookup[(arm, seed)] = {o["budget_seconds"]: o for o in observations}
    require(found == set(itertools.product(ARMS, SEEDS)), "incomplete arm/seed universe")
    return lookup


def prefix_top_k(prefix_values, k):
    """The acquisition function receives no terminal labels or costs."""
    require(set(prefix_values) == set(ARMS), "prefix must cover exactly five arms")
    require(type(k) is int and 1 <= k <= len(ARMS), "invalid shortlist size")
    for arm, value in prefix_values.items():
        number(value, f"prefix value for {arm}")
    return sorted(ARMS, key=lambda arm: (prefix_values[arm], ARMS.index(arm)))[:k]


def exact_random_shortlist(endpoint_values, k):
    require(type(k) is int and 1 <= k <= len(endpoint_values), "invalid random shortlist size")
    for value in endpoint_values.values():
        number(value, "endpoint value")
    subsets = list(itertools.combinations(endpoint_values, k))
    oracle = min(endpoint_values.values())
    best = [min(endpoint_values[arm] for arm in subset) for subset in subsets]
    return {
        "distribution": "uniform over all unordered k-arm subsets without replacement",
        "combinations": len(subsets), "expected_best_endpoint_bpb": mean(best),
        "expected_regret_bpb": mean(value - oracle for value in best),
        "probability_retaining_an_endpoint_winner": mean(value == oracle for value in best),
    }


def nominal_schedule(prefix, k):
    require(prefix in PREFIXES and type(k) is int and 1 <= k <= len(ARMS), "invalid fixed schedule")
    hypothetical = len(ARMS) * prefix + k * (ENDPOINT - prefix)
    baseline = len(ARMS) * ENDPOINT
    return {
        "kind": "counterfactual nominal training-loop-only arithmetic",
        "formula": "5 * prefix + k * (60 - prefix)",
        "all_five_prefix_seconds": len(ARMS) * prefix,
        "retained_arm_continuation_seconds": k * (ENDPOINT - prefix),
        "hypothetical_training_seconds": hypothetical,
        "all_five_to_60_training_seconds": baseline,
        "nominal_training_seconds_difference": baseline - hypothetical,
        "nominal_training_fraction_reduction": 1 - hypothetical / baseline,
        "prospectively_executed": False, "total_runtime_savings": None,
        "total_runtime_savings_status": "unknown; validation, setup, warmup, checkpointing, logging, export and scheduling overhead are not predicted",
        "timing_limit": "uses nominal budgets; actual update-boundary overshoots are not modeled",
    }


def analyze_payload(data):
    lookup = validate_payload(data)
    per_seed = []
    for seed in SEEDS:
        endpoint_values = {arm: lookup[(arm, seed)][ENDPOINT]["validation"]["bpb"] for arm in ARMS}
        oracle = min(endpoint_values.values())
        for prefix, k in itertools.product(PREFIXES, (1, 2)):
            prefix_values = {arm: lookup[(arm, seed)][prefix]["validation"]["bpb"] for arm in ARMS}
            selected = prefix_top_k(prefix_values, k)
            best_arm = min(selected, key=lambda arm: (endpoint_values[arm], ARMS.index(arm)))
            value = endpoint_values[best_arm]
            per_seed.append({
                "seed": seed, "prefix_seconds": prefix, "shortlist_size": k,
                "selected_by_prefix": selected,
                "selected_prefix_bpb": {arm: prefix_values[arm] for arm in selected},
                "best_retained_at_60": best_arm, "best_retained_endpoint_bpb": value,
                "endpoint_winners": [arm for arm in ARMS if endpoint_values[arm] == oracle],
                "endpoint_oracle_bpb": oracle, "shortlist_regret_bpb": value - oracle,
                "retained_an_endpoint_winner": value == oracle,
                "uniform_random_shortlist": exact_random_shortlist(endpoint_values, k),
                "endpoint_spread_bpb": max(endpoint_values.values()) - oracle,
            })
    summaries = []
    for prefix, k in itertools.product(PREFIXES, (1, 2)):
        group = [r for r in per_seed if r["prefix_seconds"] == prefix and r["shortlist_size"] == k]
        summaries.append({
            "prefix_seconds": prefix, "shortlist_size": k, "paired_seed_count": len(group),
            "mean_shortlist_regret_bpb": mean(r["shortlist_regret_bpb"] for r in group),
            "seed_regrets_bpb": {str(r["seed"]): r["shortlist_regret_bpb"] for r in group},
            "seeds_retaining_an_endpoint_winner": sum(r["retained_an_endpoint_winner"] for r in group),
            "mean_exact_random_regret_bpb": mean(r["uniform_random_shortlist"]["expected_regret_bpb"] for r in group),
            "nominal_schedule": nominal_schedule(prefix, k),
        })
    results = data["results"]
    phase_names = ("setup_seconds", "warmup_seconds", "evaluation_seconds", "checkpoint_seconds", "logging_seconds")
    phases = {name: sum(number(r["phase_seconds"].get(name), name) for r in results) for name in phase_names}
    return {
        "schema": "cog-surrogate-reconstructed-continuation-v1",
        "analysis_kind": "retrospective fixed-rule diagnostic; reconstructed implementation",
        "rule": {"selector": "lowest observed prefix BPB", "prefixes_seconds": list(PREFIXES),
                 "primary_prefix_seconds": 15.0, "shortlist_sizes": [1, 2], "endpoint_seconds": ENDPOINT,
                 "tie_order": list(ARMS), "learned_surrogate": False, "hyperparameter_tuning": False},
        "cohort": {"fits": 15, "architectures": 5, "paired_seeds": list(SEEDS),
                   "all_same_model_source_and_recipe": True, "test_accessed": False,
                   "outcome": "full development-validation BPB at the completed 60-second pilot horizon",
                   "adequate_training_or_capability_claim": False},
        "per_seed": per_seed, "descriptive_summaries": summaries,
        "archived_full_panel_accounting": {
            "kind": "measured archived complete-panel costs; not execution of the proposed selector",
            "training_seconds": sum(r["training_seconds"] for r in results), "phase_seconds": phases,
            "local_fit_wall_seconds": sum(number(r["end_to_end_seconds"], "local fit wall") for r in results),
            "local_fit_wall_scopes": sorted({r["end_to_end_scope"] for r in results}),
            "costs_are_not_selector_inputs": True,
            "remaining_costs": "external persistence callbacks, idle pauses, bootstrap, independent replay and export are outside local fit wall totals",
        },
        "limitations": [
            "Three paired seeds are descriptive; observations from a common fit are not independent fits.",
            "Historical endpoints were known before this reconstructed calculation; not a prospective preregistration.",
            "The 15s and 30s observations are prefixes of a common 60s schedule, not separately trained schedules.",
            "Every historical arm already completed: this diagnostic saved no historical training compute.",
            "No convergence, trained-capability, new-campaign generalization or prospective total-cost claim.",
            "Original Walsh 001, paused 002 step-64 fits, protected TEST and initial losses are excluded from selection.",
        ],
    }


def analyze_file(path):
    raw = Path(path).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == RAW_SHA256, "pinned timing-receipt hash mismatch")
    data = json.loads(raw)
    result = analyze_payload(data)
    result["source"] = {
        "repository": REPO, "commit": COMMIT,
        "path": "research/cog-mirage-walsh-002/evidence/gpu_equal_time.json",
        "raw_sha256": RAW_SHA256, "raw_bytes": len(raw), "digest_verified": True,
        "url": f"https://github.com/{REPO}/blob/{COMMIT}/research/cog-mirage-walsh-002/evidence/gpu_equal_time.json",
        "model_commit": MODEL_COMMIT, "runner_commit": RUNNER_COMMIT, "protocol_sha256": PROTOCOL_SHA256,
    }
    source_root = HERE / "sources/walsh002"
    verified, verified_buffers = {}, {}
    for name, expected in SOURCE_PINS.items():
        source_bytes = (source_root / name).read_bytes()
        require(hashlib.sha256(source_bytes).hexdigest() == expected, f"source snapshot hash mismatch: {name}")
        verified[name] = expected
        verified_buffers[name] = source_bytes
    paused = json.loads(verified_buffers["gpu_stage64.json"])
    require(len(paused["results"]) == 36 and all(r["status"] == "paused" and r["step"] == 64
            and r["full_horizon_targets"] == 3072 * 32 * 1024 and r["test_accessed"] is False
            for r in paused["results"]), "incomplete-panel inventory drift")
    result["source_verification"] = {"exact_bytes_verified_before_parsing": True, "source_snapshot_sha256": verified,
                                     "model_weights_loaded": False, "new_training_executed": False}
    result["excluded_incomplete_panel"] = {"fits": 36, "observed_step": 64, "declared_updates": 3072,
                                           "admitted_to_terminal_analysis": False}
    result["implementation_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="?", default=HERE / "sources/walsh002/gpu_equal_time.json")
    args = parser.parse_args()
    print(json.dumps(analyze_file(args.input), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
