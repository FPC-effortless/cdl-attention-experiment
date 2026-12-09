"""Reconstructed qualification and descriptive seed audit of frozen selections."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
PAIRED = ("four_paired", "eight_paired", "revision")
FROZEN_SELECTOR_SHA256 = "fbbe4724df8e2a4eb24e2b5cdfde5fadadbe75f9e51de47fedf14c0865cb7582"


def load_frozen_selection(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != FROZEN_SELECTOR_SHA256:
        raise ValueError("selector receipt differs from the authenticated frozen reconstruction")
    return json.loads(raw), raw


def required_seeds(data, exactly_three=False):
    seeds = data.get("required_seeds")
    if (not isinstance(seeds, list) or not seeds or any(type(s) is not int for s in seeds)
            or len(set(seeds)) != len(seeds) or (exactly_three and len(seeds) != 3)):
        raise ValueError("explicit distinct integer seeds required; joint gate requires three")
    return seeds


def finite_metric(values, name):
    value = values.get(name) if isinstance(values, dict) else None
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"missing or nonfinite metric: {name}")
    return value


def joint_gate(data):
    seeds = required_seeds(data, exactly_three=True)
    rows = [r for r in data["rows"] if r.get("training_regime") == "random_full"]
    groups = {}
    for row in rows:
        config, seed = row.get("config_id"), row.get("seed")
        if (not isinstance(config, str) or not config or row.get("status") != "completed"
                or type(seed) is not int or seed not in seeds or row.get("family") not in ("cog", "gqa")):
            raise ValueError("identified completed fits with known seeds and families are required")
        records = groups.setdefault(config, {})
        if seed in records:
            raise ValueError("duplicate configuration seed")
        records[seed] = row
        for name in ("language_bpb", *PAIRED):
            value = finite_metric(row.get("labels"), name)
            if value < 0 or (name in PAIRED and value > 1):
                raise ValueError("metric out of range")
    if "NN_native_native" not in groups:
        raise ValueError("native baseline required")
    for records in groups.values():
        if len(records) != 3 or set(records) != set(seeds):
            raise ValueError("exactly one fit for every required seed is required")
        if len({r["family"] for r in records.values()}) != 1:
            raise ValueError("configuration family changed between seeds")
    if any(r["family"] != "cog" for r in groups["NN_native_native"].values()):
        raise ValueError("native baseline must be COG")
    native = {seed: row["labels"]["language_bpb"] for seed, row in groups["NN_native_native"].items()}
    outcomes = []
    for config, records in sorted(groups.items()):
        checks = []
        for seed, row in sorted(records.items()):
            labels = row["labels"]
            conditions = {name: labels[name] >= 0.9 for name in PAIRED}
            limit = native[seed] + 0.05
            conditions["language_regression_at_most_0.05_bpb"] = labels["language_bpb"] <= limit
            checks.append({"seed": seed, "paired_metrics": {name: labels[name] for name in PAIRED},
                           "language_delta_from_native_bpb": labels["language_bpb"] - native[seed],
                           "language_limit_from_native_bpb": limit, "conditions": conditions,
                           "all_conditions_pass": all(conditions.values())})
        outcomes.append({"config_id": config, "family": next(iter(records.values()))["family"],
                         "seed_checks": checks, "passes_original_screening_conditions": all(c["all_conditions_pass"] for c in checks)})
    primary = [x for x in outcomes if x["family"] == "cog"]
    return {"candidate_promotion_authorized": False,
            "thresholds": {"each_paired_metric_each_seed": 0.9, "max_language_bpb_regression_each_seed": 0.05},
            "language_reference_operationalization": "NN_native_native, matched by seed",
            "comparison": "paired >= 0.9 and language_bpb <= native_bpb + 0.05; inclusive without epsilon",
            "primary_configurations": len(primary), "primary_passing": sum(x["passes_original_screening_conditions"] for x in primary),
            "all_random_full_configurations": len(outcomes),
            "all_random_full_passing": sum(x["passes_original_screening_conditions"] for x in outcomes),
            "outcomes": outcomes,
            "interpretation": "Paired criteria are necessary before independent confirmation; language criterion is necessary before promotion. The NN_native_native reference is explicit. All-zero paired outcomes determine failure independently of the language reference. Passing this audit never authorizes promotion."}


def seed_adjudication(data, selection):
    seeds = required_seeds(data)
    rows, groups = {}, {}
    for row in data["rows"]:
        if row["excluded_reason"] is not None:
            continue
        config, seed = row.get("config_id"), row.get("seed")
        if not isinstance(config, str) or type(seed) is not int or seed not in seeds or (config, seed) in rows:
            raise ValueError("invalid or duplicate configuration seed")
        rows[(config, seed)] = row
        groups.setdefault(config, set()).add(seed)
    if not rows or any(found != set(seeds) for found in groups.values()):
        raise ValueError("complete configuration seed sets required")
    metrics = {}
    for name, result in selection["metrics"].items():
        if not result.get("folds"):
            continue
        if result["direction"] not in ("minimize", "maximize"):
            raise ValueError("unknown direction")
        sign = 1 if result["direction"] == "minimize" else -1
        by_seed = {}
        for seed in seeds:
            methods = {}
            for fold in result["folds"]:
                ids = fold["heldout_config_ids"]
                if (len(ids) < 2 or len(set(ids)) != len(ids)
                        or set(ids) & set(fold.get("train_config_ids", []))
                        or any((config, seed) not in rows for config in ids)):
                    raise ValueError("invalid held-out pool")
                values = {config: finite_metric(rows[(config, seed)].get("labels"), name) for config in ids}
                oracle = min(sign * value for value in values.values())
                for method, outcome in fold["methods"].items():
                    if method == "uniform_random_exact":
                        regret = mean(sign * value for value in values.values()) - oracle
                    else:
                        chosen = outcome["selected_config_id"]
                        if chosen not in ids:
                            raise ValueError("recorded choice outside held-out pool")
                        regret = sign * values[chosen] - oracle
                    methods.setdefault(method, []).append(max(0.0, regret))
            by_seed[str(seed)] = {method: mean(values) for method, values in methods.items()}
        metrics[name] = {"unit": result["unit"], "seedwise_mean_regret": by_seed}
    return {"posthoc_descriptive_audit": True, "candidate_promotion_authorized": False,
            "choices_refit_or_changed": False, "metrics": metrics,
            "interpretation": "The original recorded choices are unchanged. Seed-specific oracles and random comparators describe archived-seed sensitivity; fitting used these seed identities in other configuration groups, so this is not new-seed transfer or independent replication."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "evidence/normalized.json")
    parser.add_argument("--selection", type=Path, default=HERE / "evidence/selector_results.json")
    parser.add_argument("--out", type=Path, default=HERE / "evidence/adjudication.json")
    args = parser.parse_args()
    from selector import validate_production_input
    raw = args.data.read_bytes()
    data = json.loads(raw)
    verification = validate_production_input(data)
    selected, selection_bytes = load_frozen_selection(args.selection)
    if selected["input_manifest_sha256"] != hashlib.sha256(raw).hexdigest():
        raise ValueError("selector receipt refers to another normalized input")
    if selected["selector_sha256"] != hashlib.sha256((HERE / "selector.py").read_bytes()).hexdigest():
        raise ValueError("selector code differs from the frozen result producer")
    result = {"candidate_promotion_authorized": False,
              "implementation_status": "reconstructed_and_frozen_after_source_recovery",
              "production_verification": verification, "input_manifest_sha256": hashlib.sha256(raw).hexdigest(),
              "selector_results_sha256": hashlib.sha256(selection_bytes).hexdigest(),
              "adjudicator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "joint_gate": joint_gate(data), "seed_sensitivity": seed_adjudication(data, selected)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"primary_joint_gate_passes": result["joint_gate"]["primary_passing"],
                      "primary_configurations": result["joint_gate"]["primary_configurations"],
                      "seed_sensitivity": result["seed_sensitivity"]["metrics"]}, indent=2))


if __name__ == "__main__":
    main()
