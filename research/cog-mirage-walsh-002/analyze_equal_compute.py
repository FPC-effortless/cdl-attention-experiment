"""Descriptive analysis of the separate, fixed-60-second training-time pilot.

Accepts the result dictionaries produced by equal_compute.py. This does not
reuse equal-data assumptions: faster arms legitimately consume longer paired
stream prefixes. No promotion or intelligence claim is computed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics

import numpy as np


ARMS = ("native", "walsh", "band", "dense_small", "transformer")
SEEDS = (17, 29, 43)
BUDGETS = (15.0, 30.0, 60.0)
THRESHOLDS = (3.0, 2.8)
CONTRASTS = (("walsh", "native"), ("walsh", "band"), ("walsh", "dense_small"),
             ("band", "native"), ("dense_small", "native"), ("transformer", "native"))
T95_DF2 = 4.302652729911275
EPS = 1e-6


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _finite(value, name, minimum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Nonfinite or nonnumeric {name}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} is below {minimum}")
    return float(value)


def _integer(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"Expected integer {name} >= {minimum}")
    return value


def _stats(values):
    if len(values) != 3:
        raise ValueError("This preregistered descriptive interval requires exactly three seeds")
    mean = statistics.mean(values)
    sd = statistics.stdev(values)
    radius = T95_DF2 * sd / math.sqrt(3)
    return {"n": 3, "mean": mean, "sample_sd": sd,
            "descriptive_t95_interval": [mean - radius, mean + radius], "df": 2}


def _prefix_hash(plan, step):
    return hashlib.sha256(np.ascontiguousarray(plan[:step], dtype="<i8").tobytes()).hexdigest()


def _validation_check(validation):
    bpb = _finite(validation["bpb"], "validation BPB", minimum=0.0)
    targets = _integer(validation["targets"], "validation targets")
    if "total_nll" in validation:
        nll = _finite(validation["total_nll"], "total validation NLL", minimum=0.0)
        if not math.isclose(nll / targets / math.log(2), bpb, rel_tol=1e-10, abs_tol=1e-10):
            raise ValueError("Validation NLL and BPB accounting disagree")
    return targets


def _validate_fit(record, supplied_plan=None):
    if record.get("status") != "complete":
        raise ValueError("A partial/failed fit cannot enter the complete 15-fit pilot analysis")
    if record.get("evidence_kind") != "real_text" or record.get("test_accessed") is not False:
        raise ValueError("Only real-text development receipts belong in this pilot")
    config = record["config"]
    if any(config.get(key) != value for key, value in (("total_seconds", 60), ("batch", 32), ("seq", 1024))):
        raise ValueError("Mismatched fixed clock budget, batch or context")
    if config.get("precision", "fp32") != "fp32":
        raise ValueError("Pilot precision must be FP32")
    declared = {"lr": 3e-4, "warmup_fraction": .1, "warmup_floor": .01,
                "final_lr_fraction": .1, "warmup_updates": 2, "weight_decay": .1,
                "device": "cuda", "threads": 2, "band": 17}
    if any(config.get(key, value) != value for key, value in declared.items()):
        raise ValueError("Changed declared optimizer, learning-rate schedule or numerical configuration")
    if tuple(config.get("betas", (.9, .95))) != (.9, .95) or tuple(config.get("endpoints", BUDGETS)) != BUDGETS:
        raise ValueError("Changed declared optimizer betas or time endpoints")
    if config.get("arm", record["arm"]) != record["arm"] or config.get("seed", record["seed"]) != record["seed"]:
        raise ValueError("Fit/configuration arm or seed identity mismatch")
    initial = record["initial_validation"]
    validation_targets = _validation_check(initial)
    observations = record["observations"]
    if not isinstance(observations, list) or len(observations) != len(BUDGETS):
        raise ValueError("Expected exactly the 15/30/60-second observations")
    observations = sorted(observations, key=lambda row: row["budget_seconds"])
    if tuple(row["budget_seconds"] for row in observations) != BUDGETS:
        raise ValueError("Missing, duplicate or changed observation clock budget")
    last_time, last_step = 0.0, 0
    for row in observations:
        budget = _finite(row["budget_seconds"], "budget", minimum=0)
        actual = _finite(row["training_seconds"], "training time", minimum=0)
        overshoot = _finite(row["overshoot_seconds"], "overshoot", minimum=0)
        duration = _finite(row["last_update_seconds"], "crossing update duration", minimum=0)
        step = _integer(row["step"], "update count")
        if actual + EPS < budget or abs(actual - budget - overshoot) > EPS:
            raise ValueError("Clock budget/actual time/overshoot accounting mismatch")
        if duration <= 0 or overshoot > duration + EPS or actual - duration > budget + EPS:
            raise ValueError("Budget overshoot exceeds one crossing update")
        if "last_update_started_seconds" in row:
            before = _finite(row["last_update_started_seconds"], "crossing update start", minimum=0)
            if before >= budget or abs(before + duration - actual) > EPS:
                raise ValueError("First-crossing update start/time accounting mismatch")
        if actual + EPS < last_time or step < last_step:
            raise ValueError("Training time or update count moved backwards")
        if row["targets"] != step * config["batch"] * config["seq"]:
            raise ValueError("Target exposure does not match completed updates")
        if _validation_check(row["validation"]) != validation_targets:
            raise ValueError("Validation target coverage changed between observations")
        last_time, last_step = actual, step
    sampler = record["sampler"]
    if sampler["seed"] != record["seed"] + 100000 or sampler["algorithm"] != "numpy.default_rng.PCG64 integers":
        raise ValueError("Sampler identity differs from the paired stream contract")
    length = _integer(sampler["train_length"], "train stream length")
    if length <= config["seq"]:
        raise ValueError("Training stream is shorter than its window")
    # Shape does not alter the ordered generator stream. The trainer emits one
    # batch of integers per update; this materializes its complete used prefix.
    generator = np.random.default_rng(sampler["seed"])
    expected = generator.integers(0, length - config["seq"],
                                 size=(last_step, config["batch"]), dtype=np.int64)
    method = "regenerated_stream_checked_against_all_recorded_observation_hashes"
    if supplied_plan is not None:
        if isinstance(supplied_plan, (str, Path)) and record.get("sample_file_sha256"):
            if hashlib.sha256(Path(supplied_plan).read_bytes()).hexdigest() != record["sample_file_sha256"]:
                raise ValueError("Saved sample file SHA-256 mismatch")
        plan = np.load(supplied_plan, allow_pickle=False) if isinstance(supplied_plan, (str, Path)) else np.asarray(supplied_plan)
        if plan.dtype != np.int64 or plan.shape != expected.shape or not np.array_equal(plan, expected):
            raise ValueError("Saved sample starts differ from the deterministic consumed stream")
        method = "saved_sample_starts_checked_against_generator_and_observation_hashes"
    else:
        plan = expected
    for row in observations:
        if _prefix_hash(plan, row["step"]) != row["sample_sha256"]:
            raise ValueError("Recorded consumed-prefix sample hash does not match its stream")
    if record.get("sample_sha256") and record["sample_sha256"] != observations[-1]["sample_sha256"]:
        raise ValueError("Terminal sample hash differs from the final observation")
    dataset = record.get("dataset")
    if dataset is not None:
        splits = dataset.get("splits", {})
        if set(splits) != {"train", "validation"} or dataset.get("test_accessed") is True:
            raise ValueError("Dataset receipt must contain train/validation only")
        if splits["train"]["bytes"] != length or splits["validation"]["bytes"] - 1 != validation_targets:
            raise ValueError("Dataset bytes and evaluated/sampled target coverage disagree")
    identity = record.get("identity")
    if identity is not None:
        if hashlib.sha256(_canonical(identity).encode()).hexdigest() != record.get("identity_sha256"):
            raise ValueError("Run identity SHA-256 mismatch")
        if identity.get("clock") != "synchronized_perf_counter":
            raise ValueError("Scientific pilot requires the synchronized wall clock")
        for key in ("config", "dataset", "sources", "environment"):
            if identity.get(key) != record.get(key):
                raise ValueError(f"Result and run identity disagree for {key}")
    return observations, plan, method


def observed_time_to_quality(initial_validation, observations, threshold):
    """First observed endpoint bracket, never an interpolated crossing time."""
    if threshold not in THRESHOLDS:
        raise ValueError("Only the preregistered 3.0 and 2.8 BPB thresholds are analyzed")
    previous_time, previous_budget = 0.0, 0.0
    previous_bpb = float(initial_validation["bpb"])
    if previous_bpb <= threshold:
        return {"threshold_bpb": threshold, "status": "attained_at_initialization",
                "first_observed_seconds": 0.0, "first_observed_nominal_budget_seconds": 0.0,
                "observation_bracket_seconds": [0.0, 0.0], "right_censored": False,
                "qualifies_at_final_observation": observations[-1]["validation"]["bpb"] <= threshold}
    for row in sorted(observations, key=lambda x: x["budget_seconds"]):
        bpb, actual = float(row["validation"]["bpb"]), float(row["training_seconds"])
        if bpb <= threshold:
            return {"threshold_bpb": threshold, "status": "first_observed_attainment",
                    "first_observed_seconds": actual,
                    "first_observed_nominal_budget_seconds": row["budget_seconds"],
                    "observation_bracket_seconds": [previous_time, actual],
                    "observation_bracket_nominal_budgets_seconds": [previous_budget, row["budget_seconds"]],
                    "previous_observed_bpb": previous_bpb, "qualifying_observed_bpb": bpb,
                    "right_censored": False,
                    "qualifies_at_final_observation": observations[-1]["validation"]["bpb"] <= threshold}
        previous_time, previous_budget, previous_bpb = actual, row["budget_seconds"], bpb
    return {"threshold_bpb": threshold, "status": "right_censored_observed_attainment",
            "first_observed_seconds": None, "observation_bracket_seconds": None,
            "right_censored": True, "censor_at_seconds": previous_time,
            "censor_at_nominal_budget_seconds": previous_budget, "last_observed_bpb": previous_bpb,
            "qualifies_at_final_observation": False}


def summarize(records, sample_plans=None):
    """Analyze all 15 result dictionaries; optionally bind actual saved arrays.

    sample_plans maps (arm, seed) to a consumed_starts.npy path or int64 array.
    Without arrays, the declared PCG64 stream is independently regenerated and
    checked against every recorded prefix hash. This checks receipt consistency,
    not independent proof that the training program used those batches.
    """
    keyed = {}
    for record in records:
        key = (record.get("arm"), record.get("seed"))
        if key in keyed:
            raise ValueError(f"Duplicate fit {key}")
        if key[0] not in ARMS or key[1] not in SEEDS:
            raise ValueError(f"Unexpected fit {key}")
        keyed[key] = record
    expected_keys = {(arm, seed) for arm in ARMS for seed in SEEDS}
    if set(keyed) != expected_keys:
        missing = sorted(expected_keys - set(keyed))
        raise ValueError(f"Complete analysis requires all 15 expected fits; missing={missing}")
    plans, observations, methods = {}, {}, []
    configurations, dataset_ids, corpus_presence, validation_counts, train_lengths = set(), set(), [], set(), set()
    for key, record in keyed.items():
        obs, plan, method = _validate_fit(record, (sample_plans or {}).get(key))
        observations[key], plans[key] = {row["budget_seconds"]: row for row in obs}, plan
        methods.append({"arm": key[0], "seed": key[1], "method": method})
        configurations.add(_canonical({k: v for k, v in record["config"].items() if k not in ("arm", "seed")}))
        validation_counts.add(record["initial_validation"]["targets"])
        train_lengths.add(record["sampler"]["train_length"])
        corpus_presence.append(record.get("dataset") is not None)
        if record.get("dataset") is not None:
            dataset_ids.add(_canonical(record["dataset"]))
    if len(configurations) != 1 or len(train_lengths) != 1 or len(validation_counts) != 1:
        raise ValueError("Paired fits have different training configuration or data lengths")
    if len(dataset_ids) > 1 or any(corpus_presence) != all(corpus_presence):
        raise ValueError("Paired corpus manifests differ or are inconsistently supplied")
    provenance_checks = {}
    for field in ("sources", "environment", "identity"):
        present = [record.get(field) is not None for record in keyed.values()]
        if any(present) != all(present):
            raise ValueError(f"Paired {field} receipts are inconsistently supplied")
        if field != "identity" and all(present):
            if len({_canonical(record[field]) for record in keyed.values()}) != 1:
                raise ValueError(f"Paired {field} receipts differ")
        provenance_checks[field + "_checked"] = all(present)

    common_prefixes, by_budget, contrasts, threshold_rows = [], [], [], []
    for budget in BUDGETS:
        for seed in SEEDS:
            common = min(observations[(arm, seed)][budget]["step"] for arm in ARMS)
            digests = {_prefix_hash(plans[(arm, seed)], common) for arm in ARMS}
            if len(digests) != 1:
                raise ValueError("Architecture-paired common stream prefix differs")
            common_prefixes.append({"budget_seconds": budget, "seed": seed,
                                    "common_updates": common, "sha256": digests.pop()})
        for arm in ARMS:
            rows = [observations[(arm, seed)][budget] for seed in SEEDS]
            by_budget.append({"budget_seconds": budget, "arm": arm, "seeds": list(SEEDS),
                              "validation_bpb": _stats([row["validation"]["bpb"] for row in rows]),
                              "actual_training_seconds": _stats([row["training_seconds"] for row in rows]),
                              "completed_updates": _stats([row["step"] for row in rows]),
                              "target_presentations": _stats([row["targets"] for row in rows]),
                              "overshoot_seconds": _stats([row["overshoot_seconds"] for row in rows]),
                              "per_seed": [{"seed": seed, **row} for seed, row in zip(SEEDS, rows)]})
        for candidate, reference in CONTRASTS:
            candidate_bpb = [observations[(candidate, seed)][budget]["validation"]["bpb"] for seed in SEEDS]
            reference_bpb = [observations[(reference, seed)][budget]["validation"]["bpb"] for seed in SEEDS]
            if min(reference_bpb) <= 0:
                raise ValueError("Relative BPB contrasts require positive reference BPB")
            differences = [a - b for a, b in zip(candidate_bpb, reference_bpb)]
            relative = [100 * (a / b - 1) for a, b in zip(candidate_bpb, reference_bpb)]
            contrasts.append({"budget_seconds": budget, "candidate": candidate, "reference": reference,
                              "sign": "negative favors candidate", "seeds": list(SEEDS),
                              "per_seed_absolute_bpb_difference": differences,
                              "per_seed_relative_bpb_difference_percent": relative,
                              "absolute_bpb_difference": _stats(differences),
                              "relative_bpb_difference_percent": _stats(relative)})
    trajectories = []
    for candidate, reference in CONTRASTS:
        deltas = [[observations[(candidate, seed)][budget]["validation"]["bpb"] -
                   observations[(reference, seed)][budget]["validation"]["bpb"]
                   for seed in SEEDS] for budget in BUDGETS]
        trajectories.append({"candidate": candidate, "reference": reference,
                             "sign": "negative favors candidate; negative change means gap moved toward candidate",
                             "budgets_seconds": list(BUDGETS),
                             "mean_absolute_bpb_gap_by_budget": [statistics.mean(values) for values in deltas],
                             "paired_gap_change_60_minus_15": _stats([b - a for a, b in zip(deltas[0], deltas[-1])]),
                             "per_seed": [{"seed": seed, "absolute_bpb_gaps": [values[i] for values in deltas]}
                                          for i, seed in enumerate(SEEDS)]})
    for arm in ARMS:
        for seed in SEEDS:
            record = keyed[(arm, seed)]
            obs = [observations[(arm, seed)][budget] for budget in BUDGETS]
            for threshold in THRESHOLDS:
                threshold_rows.append({"arm": arm, "seed": seed,
                                       **observed_time_to_quality(record["initial_validation"], obs, threshold)})
    return {
        "schema": "cog-equal-time001-analysis-v1", "fit_count": 15, "all_expected_fits_complete": True,
        "nominal_final_training_seconds": 60.0, "observation_budgets_seconds": list(BUDGETS),
        "budget_kind": "synchronized end-to-end training wall time; not FLOPs, energy or full lifecycle time",
        "architecture_promotion": False, "intelligence_retention_established": False,
        "provenance_checks": provenance_checks,
        "paired_sampler_checks": {"methods": methods, "common_prefixes": common_prefixes,
                                   "corpus_manifest_identity_checked": all(corpus_presence),
                                   "terminal_exposure_hashes_required_equal": False},
        "by_budget": by_budget, "paired_contrasts": contrasts, "paired_gap_trajectories": trajectories,
        "time_to_quality": threshold_rows,
        "limitations": [
            "Three paired seeds; df2 t intervals are descriptive and assume an appropriate seed-difference distribution; multiple endpoints/contrasts are exploratory.",
            "Clock overshoot is reported, never used to interpolate a model's quality to an invented exact-time checkpoint.",
            "Threshold brackets describe first observed endpoints only. Nonmonotone loss can cross and regress between observations; censoring does not prove no earlier unseen excursion.",
            "Regenerated/sample-array hashes verify declared paired streams and receipts, not independent proof of actual training inputs or learned capability.",
            "No small-pilot architecture verdict, equal-FLOP claim, energy inference or semantic intelligence claim is supported.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON results list/object, or directory containing fit result.json files")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plans = {}
    if args.input.is_dir():
        paths = sorted(args.input.rglob("result.json"))
        if not paths:
            paths = sorted(args.input.rglob("final.json"))
        records = []
        for path in paths:
            record = json.loads(path.read_text())
            records.append(record)
            sample = path.parent / record["sampler"]["sample_file"]
            if sample.exists():
                plans[(record["arm"], record["seed"])] = sample
    else:
        payload = json.loads(args.input.read_text())
        records = payload if isinstance(payload, list) else payload.get("results", [payload])
    analysis = summarize(records, sample_plans=plans)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(analysis, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
