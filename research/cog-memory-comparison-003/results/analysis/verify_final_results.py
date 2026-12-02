#!/usr/bin/env python3
"""Reproduce COG-003 statistics from published loss arrays and fit metadata.

This program imports NumPy, never Torch. It does not read final.npy or model
checkpoints and does not rerun a model. Recorded checkpoint digest fields are
cross-checked; independent hashing of checkpoint bytes belongs to recovery.

Default use, after restoring the output directory alongside analysis/:
    python3 analysis/verify_final_results.py

Optionally verify the separately saved independent audit:
    python3 analysis/verify_final_results.py \
        --audit analysis/independent_final_results_audit.json

Results are printed. --output creates a new JSON file only, after all checks
pass, and refuses to overwrite any existing file.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np


ARMS = ("original", "independent", "pairs", "wider")
CONTROLS = ("original", "independent", "wider")
SEED = 9401
STEPS = 8192
EXPOSURE = 33_554_432
WINDOWS = 384
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 94_103


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_json(path: Path):
    return json.loads(path.read_text())


def canonical_hash(value) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def audit(fits: Path) -> dict:
    result_path = fits / "final_results.json"
    data = read_json(result_path)
    require(data["status"] == "completed", "Final evaluation is not completed")
    require(data["steps_per_arm"] == STEPS, "Unexpected completed steps")
    require(data["additional_training_targets_per_arm"] == EXPOSURE,
            "Unexpected additional training exposure")
    require(data["final_windows"] == WINDOWS, "Unexpected window count")
    require(data["final_targets_per_arm"] == WINDOWS * 128,
            "Unexpected final evaluation exposure")
    require(data["optimizer_updates_during_evaluation"] == 0,
            "Evaluation must not update parameters")
    require(data["pretraining_seeds"] == [8242]
            and data["continuation_seeds"] == [SEED], "Unexpected seed panel")
    require(set(data["models"]) == set(ARMS), "Unexpected model set")

    values = {}
    means = {}
    training = {}
    for arm in ARMS:
        model = data["models"][arm]
        array = np.asarray(model["per_story_nats"], dtype=np.float64)
        require(array.shape == (WINDOWS,), f"{arm}: invalid loss-array shape")
        require(bool(np.isfinite(array).all()), f"{arm}: nonfinite loss")
        values[arm] = array
        mean = float(array.mean())
        perplexity = math.exp(mean)
        require(mean == model["mean_nats_per_target"], f"{arm}: mean mismatch")
        require(perplexity == model["perplexity"], f"{arm}: perplexity mismatch")
        means[arm] = {
            "recomputed_mean_nats": mean,
            "reported_mean_nats": model["mean_nats_per_target"],
            "difference": mean - model["mean_nats_per_target"],
            "recomputed_perplexity": perplexity,
            "parameters": model["parameters"],
        }

        fit = read_json(fits / f"{arm}-{SEED}.fit.json")
        receipt = read_json(fits / f"{arm}-{SEED}.receipt.json")
        identity = fit["identity"]
        digest = canonical_hash(identity)
        require(digest == fit["identity_sha256"] == receipt["identity_sha256"],
                f"{arm}: fit/receipt identity digest mismatch")
        require(identity["arm"] == arm and receipt["arm"] == arm,
                f"{arm}: incorrect arm identity")
        require(identity["continuation_seed"] == receipt["continuation_seed"] == SEED,
                f"{arm}: incorrect continuation seed")
        require(identity["budget_steps"] == receipt["steps"] == STEPS,
                f"{arm}: incorrect step count")
        require(identity["budget_targets"] == receipt["exposure"]
                == receipt["budget_targets"] == EXPOSURE,
                f"{arm}: incorrect target exposure")
        require(receipt["training_complete"] is True,
                f"{arm}: incomplete training receipt")
        require(identity == model["identity"],
                f"{arm}: result model identity differs from fit")
        require(receipt["checkpoint_sha256"] == data["checkpoint_sha256"][arm]
                == model["checkpoint_sha256"],
                f"{arm}: recorded checkpoint digest mismatch")
        milestone = receipt["retained_milestone"]
        require(milestone["sha256"] == receipt["checkpoint_sha256"]
                and milestone["identity_sha256"] == digest
                and milestone["step"] == STEPS
                and milestone["exposure"] == EXPOSURE,
                f"{arm}: endpoint milestone differs from receipt")
        normalized = copy.deepcopy(identity)
        normalized.pop("arm")
        normalized.pop("parameters")
        device = str(normalized["runtime"]["device"])
        if device == "cuda" or device.startswith("cuda:"):
            normalized["runtime"]["device"] = "cuda"
        require(normalized == data["shared_training_identity"],
                f"{arm}: shared training identity mismatch")
        require(identity["parameters"] == model["parameters"],
                f"{arm}: parameter-count mismatch")
        train_seconds = receipt["train_seconds"]
        require(train_seconds > 0, f"{arm}: invalid training duration")
        require(receipt["train_targets_per_second"] == EXPOSURE / train_seconds,
                f"{arm}: training-throughput calculation mismatch")
        training[arm] = {
            "train_seconds": train_seconds,
            "train_targets_per_second": receipt["train_targets_per_second"],
            "cuda_peak_allocated_bytes_during_training": receipt[
                "cuda_peak_allocated_bytes_during_training"],
            "peak_MiB": receipt["cuda_peak_allocated_bytes_during_training"] / 2**20,
            "development_nats": receipt["last_development"]["development_nats"],
        }

    differences = np.stack([values["pairs"] - values[arm] for arm in CONTROLS])
    samples = np.empty((len(CONTROLS), BOOTSTRAP_DRAWS), dtype=np.float64)
    generator = np.random.default_rng(BOOTSTRAP_SEED)
    # Match the prespecified evaluator's paired rows, draw order and batches.
    for start in range(0, BOOTSTRAP_DRAWS, 1000):
        count = min(1000, BOOTSTRAP_DRAWS - start)
        indices = generator.integers(0, WINDOWS, size=(count, WINDOWS))
        for j, delta in enumerate(differences):
            samples[j, start:start + count] = delta[indices].mean(axis=1)
    comparisons = {}
    for j, arm in enumerate(CONTROLS):
        name = f"pairs_minus_{arm}"
        recorded = data["paired_comparisons"][name]
        mean = float(differences[j].mean())
        interval = np.quantile(samples[j], [.025, .975]).tolist()
        lower = int((differences[j] < 0).sum())
        require(mean == recorded["mean_delta_nats"], f"{name}: mean-delta mismatch")
        require(interval == recorded["percentile_95_interval"],
                f"{name}: bootstrap-interval mismatch")
        require(lower == recorded["stories_with_lower_pairs_loss"],
                f"{name}: story-win count mismatch")
        require(recorded["bootstrap_draws"] == BOOTSTRAP_DRAWS
                and recorded["bootstrap_seed"] == BOOTSTRAP_SEED
                and recorded["story_count"] == WINDOWS
                and recorded["negative_favors_pairs"] is True
                and recorded["captures_training_seed_uncertainty"] is False,
                f"{name}: bootstrap protocol mismatch")
        comparisons[name] = {
            "mean_delta_nats": mean,
            "percentile_95_interval": interval,
            "stories_lower_pairs": lower,
            "matches_reported_mean_exactly": True,
            "matches_reported_interval_exactly": True,
            "perplexity_relative_change_percent": 100 * math.expm1(mean),
        }
    for metrics in training.values():
        metrics["train_time_change_vs_original_percent"] = 100 * (
            metrics["train_seconds"] / training["original"]["train_seconds"] - 1)
        metrics["peak_change_vs_original_percent"] = 100 * (
            metrics["cuda_peak_allocated_bytes_during_training"]
            / training["original"]["cuda_peak_allocated_bytes_during_training"] - 1)
    return {
        "status": "passed",
        "source_sha256": hashlib.sha256(result_path.read_bytes()).hexdigest(),
        "numpy_version": np.__version__,
        "raw_reserved_panel_accessed": False,
        "models_reexecuted": False,
        "checkpoint_tensor_files_read": False,
        "means": means,
        "comparisons": comparisons,
        "training_receipts": training,
        "scope": "Statistics and metadata agreement; recorded checkpoint digest "
                 "fields are checked, but checkpoint bytes are not read or hashed.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fits", type=Path, default=Path(__file__).resolve().parents[1]
                        / "output/cog-memory-compare-003/fits")
    parser.add_argument("--audit", type=Path,
                        help="Optional previous audit JSON to compare without modifying")
    parser.add_argument("--output", type=Path,
                        help="Optional NEW output JSON; existing files are never overwritten")
    args = parser.parse_args()
    result = audit(args.fits)
    if args.audit is not None:
        previous = read_json(args.audit)
        for key in ("source_sha256", "means", "comparisons", "training_receipts"):
            require(result[key] == previous[key], f"Previous audit differs: {key}")
        result["previous_audit_matches_exactly"] = True
    rendered = json.dumps(result, indent=2) + "\n"
    if args.output is not None:
        # Exclusive creation makes the optional persistence fail closed.
        with args.output.open("x") as destination:
            destination.write(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
