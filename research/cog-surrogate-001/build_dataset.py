"""Reconstruct the pinned SEARCH-002 development dataset without running models.

The aggregate and original scientific source bytes match the earlier study's
recorded hashes. This importer is a new reconstruction, not recovered code from
the lost analysis commit. Only allowlisted development labels and static
configuration properties enter the normalized table.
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
COMMIT = "5b164bc639fba66aeb450f45ab51dbd712ed88e5"
SUMMARY_SHA256 = "0e4a9d699522e66b19d2773c367b0e1bab7896a9dbd802ac0fafefd015b30a1a"
CORPUS = "2955e5b6e772cf4539615b0585c1b522f7cf168c3c8e47c95b29dc97dda40c35"
RECOVERY_INDEX_SHA256 = "ef71d899d1f6a1f87d699703823d587284ba60cee2abacb6be6a39012777da13"
SEEDS = [9501, 9511, 9529]
COHORT = "search002-random-full-1024steps-context768-development-vocab288"
FEATURES = ["parameter_count", "slow_layers", "reflection_layers", "presence_bank", "factor_address"]
METRICS = ("language_bpb", "four_paired", "eight_paired", "revision", "eight_long", "reset")
SOURCE_HASHES = {
    "PROTOCOL.md": "c490e9a8fdfbf44c7df6476b69c45613c0dde1f59dc916e3def3daa06b55215c",
    "SOURCE_LOCK.json": "52a8b1058e9e64779b12172691ae2f53caa9a2c354aac62d2685bb235d64d293",
    "knowledge.py": "10fcdb696769097d604b8a7b057d4b6ed5ab9ee1705ac1199691964b7ec2ca5a",
    "variants.py": "b86a2cf2c62dfb9c00e2a96e49d955952085afdc761d54a6c757cb288c9aa54f",
    "model.py": "eaf5ae7973957bc68330fe754a8aa6cdb1199189413fee6995aa749f809e75c8",
    "train.py": "54b08bc74e33929a0f29715a887eb322be6c29592bf762f5375a10dd79486f4e",
    "integrated.py": "6350cad96d017c702f197e9acd60e86b83a34d0297ca96b2d0e94da9443f0073",
    "aggregate.py": "61f0210ebb370e5854f535a77a75774e2c6732f35b955cc66e32c452e485f3c4",
}
RAW_MEMBER_HASHES = {
    "SS_native_native_9501_config.json": "cca60f31454407dd5f0e4f63d37c152cf5333329c79ccefd355c8f0fe8c4009b",
    "SS_native_native_9501_receipt.json": "a71882d070158074f2d0d26e6e63cf6a06224bbb9bc9c1f7317cca82f99f603f",
    "SS_native_native_9501_result.json": "03018baf69205ea7057a89cf30c7513cb6921b30275e2bfab1ef738bfc613c74",
    "SS_native_native_9501_metrics.json": "9ecd97dda88b647cf2cf0e69ce8b0bbef35ea9eb97a97c7120da54587b0c0199",
    "SS_native_native_9511_config.json": "a6e4c5b310cdc1c5f36f00dbbb0b307f47f2573078632f7099c02168b09db6ad",
    "SS_native_native_9511_receipt.json": "5657ee24a99d3bc5f6ad759f88599608e2591961f9c1a7edd61a742db4d6a0c6",
    "SS_native_native_9511_result.json": "c18ff9142777b62f07fe8dc75514a0ce4efb2f63aec6de2185a233751ceb0a98",
    "SS_native_native_9511_metrics.json": "5abc04d82c14c92d3ce72e94ced3ea1e6ccafcdf22fc04909196474a1bc5207e",
    "SS_native_native_9529_config.json": "242189558bfe3f64bb64be649ab8c4dc686ead1eef372dee956e63bf1ab68554",
    "SS_native_native_9529_receipt.json": "19dfb6a785ac11f0154f06679dd524f540ffa37fe87d25ec37ef62dd8483e8ee",
    "SS_native_native_9529_result.json": "292969822883a2e57fbcd4d03bb336ffea137a07cdc9cb757f047acce0fc6c1e",
    "SS_native_native_9529_metrics.json": "b1f631403b6410fcb1d3d45ed821b508c113ddca482a5255bb87eb198a51592f",
}
RECIPES = {
    f"{p}_{b}_{a}": [p, b, a, "random_full"]
    for p, b, a in itertools.product(("NN", "SS", "BB"), ("native", "presence"), ("native", "factor"))
}
RECIPES.update({
    "GQA": ["A0", "native", "native", "random_full"],
    "SS_native_native_mixed": ["SS", "native", "native", "random_mixed"],
    "SS_presence_factor_mixed": ["SS", "presence", "factor", "random_mixed"],
    "SS_native_native_fixed": ["SS", "native", "native", "fixed_full"],
    "SS_presence_factor_fixed": ["SS", "presence", "factor", "fixed_full"],
})


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def verify_snapshot(root: Path) -> dict:
    """Authenticate exact buffers, then cross-check three original raw fits.

    Recovery rehashed checkpoint/model bytes without deserialization. The
    routine offline verifier intentionally does not recheck omitted weight ZIPs
    and never claims a fresh replay of all 51 checkpoints.
    """
    expected = {**SOURCE_HASHES, "search-comparison.json": SUMMARY_SHA256,
                "RECOVERY_INDEX.json": RECOVERY_INDEX_SHA256, **RAW_MEMBER_HASHES}
    buffers = {}
    for name, pin in expected.items():
        raw = (root / name).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == pin, f"source hash mismatch: {name}")
        buffers[name] = raw
    # Parse only the exact authenticated buffers, never reread their paths.
    summary = json.loads(buffers["search-comparison.json"])
    recovery = json.loads(buffers["RECOVERY_INDEX.json"])
    rows = {r["arm"]: r for r in summary["results"]}
    spots = []
    for i, seed in enumerate(SEEDS):
        prefix = f"SS_native_native_{seed}_"
        result = json.loads(buffers[prefix + "result.json"])
        config = json.loads(buffers[prefix + "config.json"])
        receipt = json.loads(buffers[prefix + "receipt.json"])
        metrics = json.loads(buffers[prefix + "metrics.json"])
        require(result["config"] == config == receipt["config"], "raw config/receipt/result disagree")
        require(result["status"] == "TERMINAL_DEVELOPMENT_ONLY" and result["terminal"] is True
                and result["reload_verified"] is True, "raw terminal status is ineligible")
        require(config["arm"] == "SS_native_native" and config["seed"] == seed
                and config["steps"] == 1024 and config["targets"] == 12582912
                and config["examples4"] == config["examples8"] == 8192
                and config["corpus"] == CORPUS and config["run_id"] == "46134170029",
                "raw source/budget/execution mismatch")
        require(receipt["terminal"] is True and receipt["step"] == 1024
                and receipt["sha256"] == result["checkpoint_sha256"], "raw receipt mismatch")
        require(all(config["source"][name] == sha for name, sha in SOURCE_HASHES.items()),
                "raw scientific source ledger mismatch")
        require(RAW_MEMBER_HASHES[prefix + "metrics.json"] == result["metrics_sha256"],
                "raw metric hash declaration mismatch")
        require(metrics["text"]["targets"] == 5029184, "wrong development denominator")
        require(metrics["text"]["bpb"] == result["language_bpb"]
                == rows["SS_native_native"]["metrics"]["language_bpb"]["seedwise"][i],
                "aggregate/raw language mismatch")
        q4, q8 = metrics["cognition4"]["full"], metrics["cognition8"]
        allowed = {
            "four_paired": q4["both_correct"] / q4["pairs"],
            "eight_paired": q8["held_full"]["both_correct"] / q8["held_full"]["pairs"],
            "revision": q8["revision"]["both_correct"] / q8["revision"]["pairs"],
            "eight_long": q8["held_long"]["correct"] / 256,
            "reset": q8["revision"]["reset_correct"] / 256,
        }
        for name, value in allowed.items():
            require(value == rows["SS_native_native"]["metrics"][name]["seedwise"][i],
                    f"aggregate/raw mismatch: {name}")
        original = next(x for x in recovery["raw_spot_checks"] if x["seed"] == seed)
        spots.append({"config_id": "SS_native_native", "seed": seed,
                      "artifact_id": original["artifact_id"], "archive_sha256": original["archive_sha256"],
                      "metrics_sha256": result["metrics_sha256"],
                      "recorded_checkpoint_sha256": result["checkpoint_sha256"],
                      "recorded_model_sha256": result["model_sha256"],
                      "metric_and_receipt_crosscheck": "pass", "weights_loaded": False,
                      "weights_rehashed_by_this_command": False})
    return {"checked_source_files": {name: expected[name] for name in SOURCE_HASHES},
            "aggregate_sha256": SUMMARY_SHA256, "raw_member_sha256": RAW_MEMBER_HASHES,
            "recovery_index_sha256": RECOVERY_INDEX_SHA256, "raw_spot_checks": spots,
            "all_51_checkpoint_replay_performed": False,
            "scope": "Byte-pinned aggregate and scientific sources; 12 authenticated JSON members from three raw fits. Recovery separately hashed those three weight artifacts without loading them. No checkpoint replay."}


def extract(summary: dict) -> dict:
    """Extract a finite, explicitly allowlisted development measurement table.

    This helper accepts synthetic dictionaries for testing. Production admission
    must first authenticate the aggregate bytes with SUMMARY_SHA256.
    """
    require(summary.get("status") == "DEVELOPMENT_ONLY", "unknown or protected aggregate role")
    require(summary.get("terminal_fits") == 51, "incomplete original aggregate")
    values = summary.get("results", [])
    require(len(values) == 17 and {r.get("arm") for r in values} == set(RECIPES),
            "unexpected configuration universe")
    rows = []
    for row_index, record in enumerate(values):
        arm = record["arm"]
        require(record.get("recipe") == RECIPES[arm], f"recipe drift: {arm}")
        pattern, bank, address, regime = record["recipe"]
        count = record.get("parameters")
        require(type(count) is int and count > 0, "invalid static parameter count")
        approved = {}
        for name in METRICS:
            metric = record["metrics"][name]
            seq = metric["seedwise"]
            require(isinstance(seq, list) and len(seq) == len(SEEDS)
                    and all(type(x) in (int, float) and math.isfinite(x) for x in seq),
                    f"invalid outcome: {name}")
            require(type(metric["mean"]) in (int, float) and math.isfinite(metric["mean"])
                    and math.isclose(mean(seq), metric["mean"], rel_tol=0, abs_tol=1e-12),
                    f"aggregate mean mismatch: {name}")
            require(all(x >= 0 and (name == "language_bpb" or x <= 1) for x in seq),
                    f"outcome range: {name}")
            approved[name] = seq
        features = {"parameter_count": count, "slow_layers": 2 if pattern in ("SS", "BB") else 0,
                    "reflection_layers": 2 if pattern == "BB" else 0,
                    "presence_bank": int(bank == "presence"), "factor_address": int(address == "factor")}
        reason = "gqa_reference_only" if arm == "GQA" else ("different_training_regime" if regime != "random_full" else None)
        for i, seed in enumerate(SEEDS):
            rows.append({"run_id": f"SEARCH-002/{arm}/seed={seed}", "config_id": arm,
                         "run_id_kind": "analysis_record_id_not_execution_run_id",
                         "completion_workflow_run_id": "46134170029",
                         "actual_execution_run_id": "46134170029" if arm == "SS_native_native" else None,
                         "family": "gqa" if arm == "GQA" else "cog", "seed": seed, "status": "completed",
                         "cohort_id": COHORT, "training_regime": regime, "prediction_stage": "pre_run",
                         "features": features.copy(), "labels": {name: approved[name][i] for name in METRICS},
                         "excluded_reason": reason,
                         "source": {"path": f"sources/search002/search-comparison.json#/results/{row_index}/metrics",
                                    "sha256": SUMMARY_SHA256, "commit": COMMIT},
                         "evidence_level": "archived_development_measurement_from_verified_aggregate",
                         "training_budget": {"updates": 1024, "real_byte_targets": 12582912,
                                             "four_key_examples": 8192, "eight_key_examples": 8192}})
    return {
        "schema_version": 1, "study_id": "COG-SURROGATE-001", "cohort_id": COHORT,
        "required_seeds": SEEDS, "feature_names": FEATURES,
        "metric_specs": {name: {"unit": "bits_per_byte" if name == "language_bpb" else "fraction",
                                "direction": "minimize" if name == "language_bpb" else "maximize",
                                "role": "development", "protected": False,
                                "protocol_id": "SEARCH-002/development/full-vocab288/context768",
                                "source_field": f"results[*].metrics.{name}.seedwise"} for name in METRICS},
        "data_contract": {"corpus_manifest_sha256": CORPUS, "representation": "UTF-8 bytes plus 32 cognitive symbols",
                          "vocabulary": 288, "language_dev_targets": 5029184, "language_dev_documents": 282,
                          "language_split": "internal document partition of official WikiText-103 train",
                          "context": 768, "state_reset": "each document-contained evaluation window",
                          "cognitive_split": "development worlds; held syntax is not reserved TEST",
                          "official_test_accessed": False},
        "interpretation": {"convergence_established": False, "adequate_pretraining_established": False,
                           "cost_comparison_qualified": False, "prospective_compute_savings_measured": False,
                           "candidate_promotion_authorized": False},
        "execution_provenance": "Completion workflow reused some legacy fits. Execution run IDs are unknown except the three directly recovered SS_native_native receipts; run_id is an analysis identity.",
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=HERE / "sources/search002")
    parser.add_argument("--out", type=Path, default=HERE / "evidence")
    args = parser.parse_args()
    verification = verify_snapshot(args.sources)
    raw = (args.sources / "search-comparison.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == SUMMARY_SHA256, "aggregate changed before parsing")
    data = extract(json.loads(raw))
    data["analysis_protocol_sha256"] = digest(HERE / "PROTOCOL.md")
    args.out.mkdir(parents=True, exist_ok=True)
    for name, value in (("normalized.json", data), ("ingestion_verification.json", verification)):
        (args.out / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"rows": len(data["rows"]), "primary_fit_rows": sum(r["excluded_reason"] is None for r in data["rows"]),
                      "primary_configs": len({r["config_id"] for r in data["rows"] if r["excluded_reason"] is None}),
                      "raw_spot_checks": len(verification["raw_spot_checks"]), "raw_member_pins": len(RAW_MEMBER_HASHES)}))


if __name__ == "__main__":
    main()
