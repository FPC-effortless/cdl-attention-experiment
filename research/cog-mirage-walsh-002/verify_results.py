"""Strict receipt gate for the frozen 002 campaign; no training-source changes.

Accept only trusted self-produced run directories or checkpoint ZIPs.  Verify
recorded identities and artifact bytes before calling the exploratory analysis.
This verifies evidence consistency, not independent replay of language quality.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import io
import json
import math
from pathlib import Path
import stat
import zipfile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SCIENTIFIC_COMMIT = "b5bd460557a90f577e7da2d42071e74a27303d14"
MANIFEST_SHA256 = "7a1d6d3cd68106262997468f7ba7aa93f79f6731d60aaa8da5adc74b446b5a54"
DATA_PROVENANCE = "https://molab.marimo.io/notebooks/nb_Sp7mBGJvo5tVWuWsoMVwmN"
REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
ARMS = (
    "native", "walsh", "band", "dense_small", "transformer", "native_slow",
    "walsh_slow", "band_slow", "native_cross", "native_geo", "combined_cross", "combined_geo",
)
SEEDS = (17, 29, 43)
STEPS, BATCH, SEQ = 3072, 32, 1024
TARGETS = STEPS * BATCH * SEQ
EXPECTED_SPLITS = {
    "train": {"bytes": 541096899, "sha256": "41804ed6e092c369f049a4a29114eea709e848b076cbb716d7a14e6945c336c1"},
    "validation": {"bytes": 1148008, "sha256": "a42356f6a8ff1d25daf25ec9db49e10a537c265581b61c74604bb63231dee719"},
}
EXPECTED_DATA = {
    "dataset": "Salesforce/wikitext", "config": "wikitext-103-raw-v1",
    "revision": REVISION, "encoding": "UTF-8 row + newline; continuous split stream",
    "evidence_kind": "real_text", "splits": EXPECTED_SPLITS,
}
FILES = {"run.json", "sampler_starts.npy", "metrics.jsonl", "latest.pt", "best.pt", "progress.json", "final.json"}
MAX_BUNDLE_BYTES = 256 * 1024 * 1024
TRAINER_SOURCE_PATHS = (
    "research/cog-mirage-walsh-002/train.py", "research/cog-mirage-walsh-002/data.py",
    "research/cog-mirage-walsh-002/models.py", "research/cog-mirage-walsh-002/test_models.py",
    "research/cog-mirage-walsh-002/test_training.py",
    "research/cog-geo-fusion/cog_geo_fusion_002/model.py",
    "research/cog-geo-fusion/cog_geo_fusion_002/fusion.py",
)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_source_pins():
    raw = (HERE / "SOURCE_MANIFEST.json").read_bytes()
    require(digest(raw) == MANIFEST_SHA256, "Frozen SOURCE_MANIFEST hash mismatch")
    manifest = json.loads(raw)
    require(manifest.get("schema") == "cog-walsh002-source-v1", "Source manifest schema mismatch")
    require(manifest.get("dataset_revision") == REVISION, "Source manifest dataset revision mismatch")
    repo = HERE.parents[1]
    for name, record in manifest["files"].items():
        path = repo / name
        require(path.is_file(), f"Missing pinned source {name}")
        payload = path.read_bytes()
        require(len(payload) == record["bytes"] and digest(payload) == record["sha256"], f"Pinned source bytes changed: {name}")
    return {path: manifest["files"][path]["sha256"] for path in TRAINER_SOURCE_PATHS}


class Receipt:
    """Read only declared files; ZIP members are never extracted or executed."""

    def __init__(self, path):
        self.path = Path(path)
        self.archive = None
        if self.path.is_dir():
            require(all((self.path / name).is_file() for name in FILES), f"Incomplete run receipt: {path}")
            require(not any((self.path / name).is_symlink() for name in FILES), "Receipt contains a symbolic link")
            require(sum((self.path / name).stat().st_size for name in FILES) <= MAX_BUNDLE_BYTES, "Receipt exceeds size limit")
        else:
            self.archive = zipfile.ZipFile(self.path)
            entries = self.archive.infolist()
            names = [entry.filename for entry in entries]
            require(len(names) == len(set(names)) and set(names) == FILES, "Unexpected, duplicate or incomplete ZIP members")
            require(not any(stat.S_ISLNK(entry.external_attr >> 16) for entry in entries), "ZIP contains a symbolic link")
            require(sum(entry.file_size for entry in entries) <= MAX_BUNDLE_BYTES, "ZIP exceeds size limit")

    def read(self, name):
        require(name in FILES, "Undeclared receipt file")
        return self.archive.read(name) if self.archive is not None else (self.path / name).read_bytes()

    def json(self, name):
        return json.loads(self.read(name))

    def close(self):
        if self.archive is not None:
            self.archive.close()


def _score(value, name):
    require(isinstance(value, dict), f"Missing {name} validation record")
    require(value.get("targets") == EXPECTED_SPLITS["validation"]["bytes"] - 1, f"{name} validation target count mismatch")
    bpb, nll = value.get("bpb"), value.get("total_nll")
    require(isinstance(bpb, (int, float)) and math.isfinite(bpb) and bpb > 0, f"Invalid {name} BPB")
    require(isinstance(nll, (int, float)) and math.isfinite(nll) and nll > 0, f"Invalid {name} NLL")
    require(math.isclose(bpb, nll / value["targets"] / math.log(2), rel_tol=1e-12, abs_tol=1e-12), f"{name} BPB/NLL mismatch")


def _same_tensors(left, right):
    require(isinstance(left, dict) and isinstance(right, dict) and bool(left) and left.keys() == right.keys(), "Best model state keys mismatch")
    for key in left:
        require(torch.is_tensor(left[key]) and torch.is_tensor(right[key]) and torch.equal(left[key], right[key]), f"Best model tensor mismatch: {key}")


def validate_receipt(path, expected_sources=None):
    expected_sources = load_source_pins() if expected_sources is None else expected_sources
    reader = Receipt(path)
    try:
        run, result = reader.json("run.json"), reader.json("final.json")
        identity = run.get("identity", {})
        require(identity.get("schema") == "cog-walsh002-training-v1", "Training identity schema mismatch")
        config = identity.get("config", {})
        arm, seed = config.get("arm"), config.get("seed")
        require(arm in ARMS, f"Unexpected arm: {arm}")
        require(seed in SEEDS and type(seed) is int, f"Unexpected seed: {seed}")
        expected_config = {
            "arm": arm, "seed": seed, "total_steps": STEPS, "batch": BATCH, "seq": SEQ,
            "lr": 3e-4, "threads": 2, "eval_every": 256, "device": "cuda", "precision": "fp32",
            "band": 17, "weight_decay": .1, "betas": [.9, .95],
        }
        require(config == expected_config, "Training configuration differs from the frozen full-horizon protocol")
        require(identity.get("dataset") == EXPECTED_DATA, "Pinned corpus identity/byte hashes mismatch")
        require(identity.get("sources") == expected_sources, "Pinned training source hashes mismatch")
        identity_sha = digest(canonical(identity).encode())
        require(run.get("identity_sha256") == identity_sha, "run.json identity hash mismatch")
        for version in ("torch_version", "numpy_version"):
            require(isinstance(identity.get(version), str) and identity[version], f"Missing {version}")
        require(isinstance(run.get("hardware"), str) and run["hardware"], "Missing hardware identity")
        require(run.get("full_horizon_targets") == TARGETS and run.get("test_accessed") is False, "Run horizon/TEST contract mismatch")
        metadata = run.get("dataset_manifest", {})
        require(metadata.get("schema") == "cog-walsh002-data-v1" and metadata.get("test_accessed") is False, "Dataset manifest schema/TEST contract mismatch")
        require(set(metadata.get("splits", {})) == set(EXPECTED_SPLITS), "Dataset manifest split mismatch")
        for key in ("dataset", "config", "revision", "encoding", "evidence_kind"):
            require(metadata.get(key) == EXPECTED_DATA[key], f"Dataset manifest {key} mismatch")
        for split, expected in EXPECTED_SPLITS.items():
            require(all(metadata["splits"][split].get(key) == value for key, value in expected.items()), f"Dataset manifest {split} hashes mismatch")

        require(result.get("schema") == "cog-walsh002-result-v1", "Result schema mismatch")
        require(result.get("identity_sha256") == identity_sha, "Result identity hash mismatch")
        require((result.get("arm"), result.get("seed")) == (arm, seed), "Result arm/seed mismatch")
        require(result.get("evidence_kind") == "real_text" and result.get("test_accessed") is False, "Result evidence/TEST contract mismatch")
        step = result.get("step")
        require(type(step) is int and 0 <= step <= STEPS, "Result step is outside the fixed horizon")
        expected_status = "complete" if step == STEPS else "paused"
        require(result.get("status") == expected_status, "Result status/step inconsistency")
        require(result.get("targets") == step * BATCH * SEQ and result.get("full_horizon_targets") == TARGETS, "Result targets/step mismatch")
        _score(result.get("initial_validation"), "initial")
        _score(result.get("final_validation"), "final")
        require(result.get("validation_bpb") == result["final_validation"]["bpb"], "Result current validation score mismatch")
        best_step = result.get("best_step")
        require(type(best_step) is int and 0 <= best_step <= step, "Best step outside consumed prefix")
        require(best_step == 0 or best_step == STEPS or best_step % 256 == 0, "Best step is not a prespecified selection opportunity")

        plan = np.load(io.BytesIO(reader.read("sampler_starts.npy")), allow_pickle=False)
        expected_plan = np.random.default_rng(seed + 100_000).integers(
            0, EXPECTED_SPLITS["train"]["bytes"] - SEQ, size=(STEPS, BATCH), dtype=np.int64,
        )
        require(plan.dtype == np.dtype("int64") and plan.shape == (STEPS, BATCH) and np.array_equal(plan, expected_plan), "Actual sample plan differs from the frozen seed/corpus schedule")
        plan_sha = digest(plan.astype("<i8", copy=False).tobytes())
        prefix_sha = digest(plan[:step].astype("<i8", copy=False).tobytes())
        require(run.get("sample_plan_sha256") == plan_sha and result.get("sample_plan_sha256") == plan_sha and result.get("sample_sha256") == prefix_sha, "Sample plan/consumed-prefix hash mismatch")

        latest_raw, best_raw = reader.read("latest.pt"), reader.read("best.pt")
        require(digest(latest_raw) == result.get("latest_checkpoint_sha256"), "Latest checkpoint file SHA-256 mismatch")
        require(digest(best_raw) == result.get("best_checkpoint_sha256"), "Best checkpoint file SHA-256 mismatch")
        # Restricted tensor/primitive loading and CPU remapping; no CUDA is needed.
        latest = torch.load(io.BytesIO(latest_raw), map_location="cpu", weights_only=True)
        best = torch.load(io.BytesIO(best_raw), map_location="cpu", weights_only=True)
        require(latest.get("schema") == "cog-walsh002-checkpoint-v1", "Checkpoint schema mismatch")
        require(latest.get("identity_sha256") == identity_sha and best.get("identity_sha256") == identity_sha, "Checkpoint source/data/config identity mismatch")
        require(latest.get("step") == step and best.get("step") == best_step and latest.get("best_step") == best_step, "Checkpoint step mismatch")
        require(latest.get("sample_plan_sha256") == plan_sha and latest.get("sample_sha256") == prefix_sha, "Checkpoint sample hashes mismatch")
        require(latest.get("initial_validation") == result["initial_validation"] and latest.get("current_validation") == result["final_validation"], "Checkpoint validation receipts mismatch")
        require(latest.get("best_validation") == result.get("best_validation_bpb") == best.get("validation_bpb"), "Best checkpoint score mismatch")
        _same_tensors(latest.get("best_model"), best.get("model"))
        require(isinstance(latest.get("model"), dict) and bool(latest["model"]), "Missing model tensors")
        require(all(torch.is_tensor(value) and bool(torch.isfinite(value).all()) for value in latest["model"].values()), "Nonfinite or invalid model tensors")
        require(isinstance(latest.get("optimizer"), dict) and {"state", "param_groups"} <= latest["optimizer"].keys(), "Missing optimizer recovery state")
        require(torch.is_tensor(latest.get("torch_rng")), "Missing RNG recovery state")
        history = reader.read("metrics.jsonl")
        require(latest.get("metrics_bytes") == len(history) and latest.get("metrics_sha256") == digest(history), "Metrics history does not match the checkpoint")
        events = [json.loads(line) for line in history.splitlines() if line]
        evaluations = [event for event in events if event.get("event") == "validation"]
        require(bool(evaluations) and evaluations[0].get("step") == 0 and evaluations[-1].get("step") == step, "Missing initial/terminal validation history")
        require(evaluations[0].get("validation") == result["initial_validation"] and evaluations[-1].get("validation") == result["final_validation"], "Validation metrics history differs from result")
        progress = reader.json("progress.json")
        require(progress.get("step") == step and progress.get("latest_sha256") == digest(latest_raw), "Progress checkpoint identity mismatch")
        environment = {key: identity[key] for key in ("torch_version", "numpy_version")}
        environment["hardware"] = run["hardware"]
        return {"result": result, "environment": environment, "input": str(path), "identity_sha256": identity_sha}
    finally:
        reader.close()


def discover_receipts(paths):
    discovered = []
    for path in paths:
        path = Path(path)
        if path.is_dir() and not (path / "run.json").is_file():
            discovered.extend(sorted(child for child in path.iterdir()
                                     if (child.is_dir() and (child / "run.json").is_file()) or
                                     (child.is_file() and child.suffix.lower() == ".zip")))
        else:
            discovered.append(path)
    require(bool(discovered), "No run directories or checkpoint ZIPs found")
    return discovered


def verify_panel(paths):
    if isinstance(paths, (str, Path)):
        paths = [paths]
    pins = load_source_pins()
    checked = [validate_receipt(path, pins) for path in discover_receipts(paths)]
    seen = set()
    environments = set()
    steps = set()
    for item in checked:
        result = item["result"]
        key = (result["arm"], result["seed"])
        require(key not in seen, f"Duplicate arm/seed receipt: {key}")
        seen.add(key)
        environments.add(canonical(item["environment"]))
        steps.add(result["step"])
    require(len(environments) == 1, "Mixed framework versions or hardware in paired panel")
    require(len(steps) == 1, "Mixed exposure steps in paired panel")
    # Source bytes have already been checked against the immutable manifest.
    analysis = importlib.import_module("analyze")
    require(Path(analysis.__file__).resolve() == HERE / "analyze.py", "Wrong analysis module loaded")
    summary = analysis.summarize([item["result"] for item in checked])
    full = len(seen) == len(ARMS) * len(SEEDS) and steps == {STEPS} and summary["all_full_horizon"]
    noninferiority = None
    benefits = []
    benefit_pairs = {("walsh", "band"), ("native_geo", "native_cross"), ("combined_geo", "combined_cross")}
    for comparison in summary["contrasts"]:
        comparison.pop("one_percent_noninferiority", None)
        pair = (comparison["candidate"], comparison["reference"])
        interval = comparison["paired_t_95_percent_interval"]
        if pair == ("walsh", "native"):
            noninferiority = {"candidate": "walsh", "reference": "native", "relative_margin_percent": 1.0,
                             "nominal_95_percent_interval": interval,
                             "passed": bool(full and interval is not None and interval[1] < 1.0)}
        if pair in benefit_pairs:
            benefits.append({"candidate": pair[0], "reference": pair[1],
                             "nominal_95_percent_interval": interval,
                             "benefit_supported": bool(full and interval is not None and interval[1] < 0.0)})
    return {
        "schema": "cog-walsh002-verified-panel-v1", "valid_receipt_panel": True,
        "scientific_source_commit": SCIENTIFIC_COMMIT, "source_manifest_sha256": MANIFEST_SHA256,
        "corpus_hash_provenance": DATA_PROVENANCE, "dataset": EXPECTED_DATA,
        "verified_fits": len(seen), "expected_fits": 36, "step": next(iter(steps)),
        "full_horizon_panel": full, "prefix_descriptive_only": not full,
        "architecture_promotion_approved": False, "intelligence_retention_established": False,
        "environment": checked[0]["environment"],
        "language_noninferiority_vs_native": noninferiority, "exploratory_incremental_benefits": benefits,
        "analysis": summary,
        "verified_inputs": [{key: item[key] for key in ("input", "identity_sha256")} for item in checked],
        "limitations": [
            "Receipt and byte integrity are verified; training execution and inference scores are not independently replayed here.",
            "Three paired seeds and nominal unadjusted intervals remain exploratory across multiple comparisons.",
            "A language-loss gate alone cannot authorize architecture promotion; semantic competence and measured lifecycle cost remain separate.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = verify_panel(args.inputs)
    except (ValueError, OSError, zipfile.BadZipFile) as error:
        result = {"schema": "cog-walsh002-verified-panel-v1", "valid_receipt_panel": False,
                  "architecture_promotion_approved": False, "error": str(error)}
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    raise SystemExit(0 if result["valid_receipt_panel"] else 1)


if __name__ == "__main__":
    main()
