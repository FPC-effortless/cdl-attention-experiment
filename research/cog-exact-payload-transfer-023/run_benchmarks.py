"""Replay sealed repairs operationally, then measure their fixed CPU costs.

This continuation performs zero fitting, selection, optimizer updates, or TEST
access.  It consumes the finished diagnostic run and preserves that evidence.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_diagnostic import (  # Reuses the fail-closed TRAIN/DEV split guard.
    PARENT, BINDING, SEEDS, assert_pins, data021, load_model,
    read_verified_archive, tensor_digest, weights_digest,
)
from payload_transfer import trace_model, decode_messages
from repair_model import apply_repair
from benchmark_repairs import benchmark

BENCHMARK_ARMS = (
    "native", "native_o4", "native_protected", "matrix_no_query",
    "matrix_o4", "matrix_protected", "attention",
)
REPAIR_ARMS = (
    "native_o4", "native_protected", "native_full_protection",
    "matrix_o4", "matrix_protected", "matrix_full_protection",
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_new(path, obj):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def source_receipt():
    paths = [HERE / name for name in (
        "run_benchmarks.py", "benchmark_repairs.py", "repair_model.py",
        "run_diagnostic.py", "payload_transfer.py", "protected_ridge.py", "PROTOCOL.md",
    )]
    paths += [BINDING / name for name in (
        "verify_source.py", "diagnose_frozen021.py", "bridge021.py",
    )]
    paths += [PARENT / name for name in ("data.py", "models.py", "train.py")]
    return {str(path.relative_to(HERE.parent)): sha(path) for path in paths}


def input_receipt(batch):
    return {
        "family_ids": batch.family_ids,
        "keys_sha256": tensor_digest(batch.k), "values_sha256": tensor_digest(batch.v),
        "tokens_sha256": tensor_digest(batch.tokens),
    }


def compare_predictions(actual, expected, name):
    predicted = actual.argmax(-1)
    reference = torch.tensor(expected, dtype=torch.long)
    differences = int(predicted.ne(reference).sum())
    if differences:
        raise RuntimeError(f"sealed operational prediction mismatch: {name}, {differences} positions")
    return {"positions": predicted.numel(), "prediction_differences": 0}


@torch.inference_mode()
def replay_operational(seed, original, attention, repaired, outcomes):
    result = {"data_seed": seed + 2300001, "split": "dev", "families": 256, "views": 5, "panels": {}}
    operational = {"native": original, "matrix_no_query": apply_repair(original, matrix_only=True), "attention": attention}
    operational.update(repaired)
    for records in (8, 16):
        reference = outcomes[str(seed)]["validation"][str(records)]
        collected = defaultdict(list)
        features = {"native": [], "matrix": []}
        inputs = []
        for view in range(5):
            batch = data021.make_family_batch(seed + 2300001, 256, records, "dev", view)
            if view == 0 and list(batch.family_ids) != reference["family_ids"]:
                raise RuntimeError("validation family identities differ from sealed run")
            if batch.values.tolist() != reference["targets"][view]:
                raise RuntimeError("validation targets differ from sealed run")
            inputs.append(input_receipt(batch))
            trace = trace_model(original, *batch.model_inputs())
            features["native"].append(trace["features"])
            features["matrix"].append(decode_messages(original, trace, trace["before_query_message"])["features"])
            for name, model in operational.items():
                collected[name].append(model(*batch.model_inputs())["values"])
        features = {path: torch.stack(rows) for path, rows in features.items()}
        rows = {}
        for name, logits in collected.items():
            actual = torch.stack(logits)
            receipt = compare_predictions(actual, reference["arms"][name]["predictions"], f"{seed}/{records}/{name}")
            if name != "attention":
                path = "matrix" if name.startswith("matrix") else "native"
                model = operational[name]
                cached = F.linear(features[path], model.read.weight, model.read.bias).reshape(5, 256, 2, 8)
                error = float((actual - cached).abs().max())
                if error > 2e-5 or not torch.equal(actual.argmax(-1), cached.argmax(-1)):
                    raise RuntimeError(f"operational/cached-head mismatch: {seed}/{records}/{name}, {error}")
                receipt.update(cached_head_logits_max_abs=error, cached_head_logits_equal=torch.equal(actual, cached))
            rows[name] = receipt
        result["panels"][str(records)] = {"arms": rows, "input_receipts": inputs}
    return result


def summarize(results):
    rows = []
    for records in (8, 16):
        for arm in BENCHMARK_ARMS:
            seed_rows = [results[str(seed)]["benchmark"]["panels"][str(records)]["arms"][arm] for seed in SEEDS]
            metrics = list(seed_rows[0]["medians_ms"])
            rows.append({
                "records": records, "arm": arm,
                "mean_of_three_seed_medians_ms": {metric: statistics.mean(row["medians_ms"][metric] for row in seed_rows) for metric in metrics},
                "mean_of_three_seed_p95_ms": {metric: statistics.mean(row["p95_ms"][metric] for row in seed_rows) for metric in metrics},
                "state_logical_bytes": sorted({row["state"]["logical_bytes"] for row in seed_rows}),
                "state_backing_bytes": sorted({row["state"]["backing_bytes"] for row in seed_rows}),
                "all_restore_continuation_checks_passed": all(check["passed"] for row in seed_rows for check in row["parity"].values()),
                "all_restore_continuation_checks_equal": all(check["bitwise_equal"] for row in seed_rows for check in row["parity"].values()),
            })
    return rows


@torch.inference_mode()
def run(run_directory, output):
    run_directory, output = Path(run_directory).resolve(), Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    log_path = output.with_suffix(".log")
    summary_path = output.with_name(output.stem + "_SUMMARY.json")
    if any(path.exists() for path in (output, log_path, summary_path)):
        raise RuntimeError("benchmark outputs already exist; preserve evidence and use a new output name")
    with log_path.open("x", encoding="utf-8") as log:
        def emit(value):
            line = json.dumps(value, sort_keys=True, allow_nan=False)
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()
        started = time.perf_counter()
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        original_sources = json.loads((run_directory / "RUN_STARTED.json").read_text())["sources"]
        for name, digest in original_sources.items():
            if sha(HERE / name) != digest:
                raise RuntimeError(f"source differs from the finished diagnostic run: {name}")
        verification = json.loads((run_directory / "VERIFICATION.json").read_text())
        seal = json.loads((run_directory / "SELECTION_SEAL.json").read_text())
        if sha(run_directory / "SELECTION_SEAL.json") != verification["selection_seal_sha256"]:
            raise RuntimeError("selection seal identity mismatch")
        outcomes = json.loads((run_directory / "OUTCOMES.json").read_text())
        inputs_to_preserve = {
            name: sha(run_directory / name) for name in (
                "RUN_STARTED.json", "VERIFICATION.json", "SELECTION_SEAL.json", "OUTCOMES.json",
                *(f"repairs_seed{seed}.pt" for seed in SEEDS),
            )
        }
        sources = source_receipt()
        pins = assert_pins(PARENT)
        archive, manifest = read_verified_archive()
        if manifest["archive"]["sha256"] != verification["archive_sha256"]:
            raise RuntimeError("archive differs from finished diagnostic run")
        results = {}
        replay_positions, replay_batches, max_logit_error = 0, 0, 0.0
        for seed in SEEDS:
            original, cog_identity = load_model(archive, manifest, seed, "cog")
            attention, attention_identity = load_model(archive, manifest, seed, "attention")
            if {"cog": cog_identity, "attention": attention_identity} != verification["checkpoints"][str(seed)]:
                raise RuntimeError("original checkpoint receipt changed")
            before = {"cog": weights_digest(original), "attention": weights_digest(attention)}
            repair_path = run_directory / f"repairs_seed{seed}.pt"
            selected = seal["selections"][str(seed)]
            if sha(repair_path) != selected["repair_sha256"]:
                raise RuntimeError("repair archive differs from selection seal")
            updates = torch.load(repair_path, map_location="cpu", weights_only=True)["updates"]
            if set(updates) != set(REPAIR_ARMS):
                raise RuntimeError("unexpected saved repair arms")
            for arm, delta in updates.items():
                if tensor_digest(delta) != selected["update_receipts"][arm]["delta_sha256"]:
                    raise RuntimeError("saved repair tensor differs from sealed receipt")
            deployed = {arm: apply_repair(original, delta, matrix_only=arm.startswith("matrix")) for arm, delta in updates.items()}
            replay = replay_operational(seed, original, attention, deployed, outcomes)
            for panel in replay["panels"].values():
                for arm in panel["arms"].values():
                    replay_positions += arm["positions"]
                    replay_batches += 5
                    max_logit_error = max(max_logit_error, arm.get("cached_head_logits_max_abs", 0.0))
            emit({"phase": "operational_replay", "seed": seed, "prediction_differences": 0, "cached_head_logits_max_abs_so_far": max_logit_error})
            arms = {
                "native": original,
                "native_o4": deployed["native_o4"], "native_protected": deployed["native_protected"],
                "matrix_no_query": apply_repair(original, matrix_only=True),
                "matrix_o4": deployed["matrix_o4"], "matrix_protected": deployed["matrix_protected"],
                "attention": attention,
            }
            inputs, input_receipts = {}, {}
            for records in (8, 16):
                batch = data021.make_family_batch(seed + 300002, 1, records, "dev", 0)
                inputs[records] = batch.model_inputs()
                input_receipts[str(records)] = input_receipt(batch)
            measured = benchmark(arms, inputs, repeats=40, warmups=8, seed=seed + 230612)
            if before != {"cog": weights_digest(original), "attention": weights_digest(attention)}:
                raise RuntimeError("benchmark modified original model tensors")
            results[str(seed)] = {
                "checkpoints": {"cog": cog_identity, "attention": attention_identity},
                "repair_file_sha256": sha(repair_path), "operational_replay": replay,
                "benchmark_input_seed": seed + 300002, "benchmark_split": "dev",
                "benchmark_input_receipts": input_receipts, "benchmark": measured,
                "original_model_tensors_unchanged": True,
            }
            emit({"phase": "benchmark", "seed": seed, "whole_request_medians_ms": {
                n: {arm: row["medians_ms"]["whole_request_ms"] for arm, row in p["arms"].items()}
                for n, p in measured["panels"].items()}, "parity_passed": True})
        if sources != source_receipt():
            raise RuntimeError("benchmark implementation changed during execution")
        for name, digest in inputs_to_preserve.items():
            if sha(run_directory / name) != digest:
                raise RuntimeError(f"finished diagnostic evidence changed: {name}")
        result = {
            "schema": "cog_exact_payload_023.operational_replay_and_cpu_costs.v1",
            "utc_finished": datetime.now(timezone.utc).isoformat(),
            "source_sha256": sources, "frozen_021_git_blob_pins": pins,
            "diagnostic_evidence_sha256": inputs_to_preserve,
            "original_diagnostic_sources_unchanged": True,
            "archive_sha256": manifest["archive"]["sha256"], "parts_verified": 27, "members_verified": 214,
            "seeds": list(SEEDS), "optimizer_updates": 0, "closed_form_fits": 0,
            "protected_test_generated_or_evaluated": False,
            "operational_replay_prediction_positions": replay_positions,
            "operational_replay_batches": replay_batches,
            "operational_replay_prediction_differences": 0,
            "cached_head_logits_max_abs": max_logit_error,
            "results": results, "total_elapsed_seconds": time.perf_counter() - started,
        }
        save_new(output, result)
        summary = summarize(results)
        save_new(summary_path, {"aggregation": "arithmetic mean of three per-seed medians/p95; not pooled percentile", "rows": summary})
        emit({"finished": True, "output": str(output), "sha256": sha(output),
              "prediction_positions": replay_positions, "prediction_differences": 0,
              "cached_head_logits_max_abs": max_logit_error, "elapsed_seconds": result["total_elapsed_seconds"]})
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=HERE / "evidence" / "run-20261206")
    parser.add_argument("--out", type=Path, default=HERE / "evidence" / "CPU_BENCHMARKS.json")
    args = parser.parse_args()
    run(args.run, args.out)
