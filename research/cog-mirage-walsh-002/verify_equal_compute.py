"""Verify the fixed 60-second pilot's exported bytes and receipt consistency.

This CPU-only verifier never trains a model or claims to replay GPU inference.
It checks pinned source/corpus identities, the actual saved sampler arrays,
every update's independently recomputed clock/LR accounting, restricted-loaded
checkpoint tensors and all 45 endpoint snapshot receipts. An optional outer
GPU replay record is cross-checked as supplied evidence, not performed here.
"""

from __future__ import annotations

import argparse
from bisect import bisect_left
from datetime import datetime
import hashlib
import importlib
import io
import json
import math
from pathlib import Path
import platform
import stat
import time
import zipfile

import numpy as np
import torch

from verify_results import (EXPECTED_DATA, EXPECTED_SPLITS, MANIFEST_SHA256,
                            canonical, digest, load_source_pins, require)


HERE = Path(__file__).resolve().parent
CORE_COMMIT = "b5bd460557a90f577e7da2d42071e74a27303d14"
RUNNER_COMMIT = "be6a4f10661b746c613df68a64f57fcf26e5eeee"
RUNNER_SHA256 = "2eee44f09aee9d41cd90d728ed6b315f85f26ba8f090c1cd96183c373e108345"
PROTOCOL_SHA256 = "7e6d2e3f7e73c097a29c6d7d18f3470313c489c11e1692d4d0706518b1b1e676"
ARMS = ("native", "walsh", "band", "dense_small", "transformer")
SEEDS = (17, 29, 43)
BUDGETS = (15.0, 30.0, 60.0)
ORDER = (("native", 17), ("walsh", 17), ("band", 17), ("dense_small", 17), ("transformer", 17),
         ("transformer", 29), ("walsh", 29), ("dense_small", 29), ("native", 29), ("band", 29),
         ("band", 43), ("dense_small", 43), ("transformer", 43), ("native", 43), ("walsh", 43))
FILES = {"run.json", "progress.json", "final.json", "metrics.jsonl", "consumed_starts.npy", "latest.pt",
         "endpoint-15s.pt", "endpoint-30s.pt", "endpoint-60s.pt"}
OUTER_NAMES = {f"fits/{arm}-{seed}.zip" for arm, seed in ORDER} | {"gpu_evidence.json", "README.txt"}
MAX_BUNDLE_BYTES = 256 * 1024 * 1024
MAX_OUTER_BYTES = 4 * 1024 * 1024 * 1024
EPS = 1e-8


def file_hash(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def finite(value, name, minimum=0.0):
    require(type(value) in (int, float) and math.isfinite(value) and value >= minimum,
            f"Invalid finite {name}")
    return float(value)


def close(left, right, name):
    require(math.isclose(float(left), float(right), rel_tol=1e-12, abs_tol=EPS), f"{name} mismatch")


def score(value, name):
    require(isinstance(value, dict) and value.get("targets") == EXPECTED_SPLITS["validation"]["bytes"] - 1,
            f"{name} validation target coverage mismatch")
    bpb, nll = finite(value.get("bpb"), name + " BPB"), finite(value.get("total_nll"), name + " NLL")
    close(bpb, nll / value["targets"] / math.log(2), name + " BPB/NLL")


def prefix_hash(array, step=None):
    selected = array if step is None else array[:step]
    return digest(np.ascontiguousarray(selected, dtype="<i8").tobytes())


def expected_config(arm, seed):
    return {"arm": arm, "seed": seed, "total_seconds": 60.0, "endpoints": list(BUDGETS),
            "batch": 32, "seq": 1024, "lr": 3e-4, "warmup_fraction": .1, "warmup_floor": .01,
            "final_lr_fraction": .1, "warmup_updates": 2, "threads": 2, "device": "cuda",
            "precision": "fp32", "band": 17, "weight_decay": .1, "betas": [.9, .95], "max_steps": 100000}


def independent_lr(seconds):
    """Recompute from the preregistered formula, without importing the runner."""
    t = min(60.0, max(0.0, seconds))
    if t <= 6.0:
        return 3e-4 * max(.01, t / 6.0)
    return 3e-4 * (.1 + .9 * (1 + math.cos(math.pi * (t - 6.0) / 54.0)) / 2)


def pinned_sources():
    dependencies = load_source_pins()  # Also verifies all sixteen scientific files.
    require(file_hash(HERE / "equal_compute.py") == RUNNER_SHA256, "Frozen equal-time runner changed")
    require(file_hash(HERE / "EQUAL_COMPUTE_PROTOCOL.md") == PROTOCOL_SHA256, "Frozen equal-time protocol changed")
    return {"model_commit": CORE_COMMIT, "model_manifest_sha256": MANIFEST_SHA256,
            "protocol_sha256": PROTOCOL_SHA256, "frozen_training_dependencies": dependencies,
            "equal_compute_sha256": RUNNER_SHA256}


def _zip_members(archive, expected, limit, label):
    entries = archive.infolist()
    names = [entry.filename for entry in entries]
    require(len(names) == len(set(names)) and set(names) == set(expected), f"{label}: unexpected, duplicate or incomplete members")
    require(not any(entry.is_dir() or stat.S_ISLNK(entry.external_attr >> 16) or entry.flag_bits & 1 for entry in entries),
            f"{label}: directory, symbolic-link or encrypted member")
    require(sum(entry.file_size for entry in entries) <= limit, f"{label}: uncompressed size limit exceeded")


class Receipt:
    """Read exact declared members without extracting ZIP paths or executing code."""
    def __init__(self, source, label=None):
        self.label = str(label if label is not None else source)
        self.archive = None
        self.path = None
        self.bundle_sha256 = None
        self.bundle_bytes = None
        if isinstance(source, bytes):
            self.bundle_sha256, self.bundle_bytes = digest(source), len(source)
            self.archive = zipfile.ZipFile(io.BytesIO(source))
        else:
            self.path = Path(source)
            if self.path.is_dir():
                require({p.name for p in self.path.iterdir()} == FILES, "Directory receipt must contain exactly nine members")
                require(all((self.path / name).is_file() and not (self.path / name).is_symlink() for name in FILES),
                        "Directory receipt contains a non-file or symbolic link")
                require(sum((self.path / name).stat().st_size for name in FILES) <= MAX_BUNDLE_BYTES, "Receipt size limit exceeded")
            else:
                self.bundle_sha256, self.bundle_bytes = file_hash(self.path), self.path.stat().st_size
                self.archive = zipfile.ZipFile(self.path)
        if self.archive is not None:
            _zip_members(self.archive, FILES, MAX_BUNDLE_BYTES, "Inner bundle")

    def read(self, name):
        require(name in FILES, "Undeclared receipt member")
        return self.archive.read(name) if self.archive is not None else (self.path / name).read_bytes()

    def close(self):
        if self.archive is not None:
            self.archive.close()


def environment_check(environment):
    require(isinstance(environment, dict), "Missing numerical environment")
    for name, expected in (("device", "cuda"), ("precision", "fp32"), ("tf32", False),
                           ("default_dtype", "torch.float32"), ("autocast_enabled", False),
                           ("deterministic_algorithms", True), ("threads", 2)):
        require(environment.get(name) == expected, f"Numerical environment {name} mismatch")
    for name in ("torch", "numpy", "python", "platform", "cuda_runtime"):
        require(isinstance(environment.get(name), str) and bool(environment[name]), f"Missing environment {name}")
    require(type(environment.get("cudnn")) is int and environment["cudnn"] > 0, "Missing cuDNN identity")
    gpu = environment.get("gpu", {})
    require(isinstance(gpu.get("name"), str) and bool(gpu["name"]), "Missing actual GPU name")
    require(type(gpu.get("total_memory_bytes")) is int and gpu["total_memory_bytes"] > 0, "Invalid GPU memory identity")
    require(type(gpu.get("index")) is int and gpu["index"] >= 0, "Invalid GPU device index")
    require(isinstance(gpu.get("capability"), list) and len(gpu["capability"]) == 2 and
            all(type(x) is int and x >= 0 for x in gpu["capability"]), "Invalid GPU capability identity")
    require(isinstance(gpu.get("uuid"), str) and bool(gpu["uuid"]), "Missing GPU UUID field")
    require(environment.get("nvidia_driver_inventory") is None or isinstance(environment["nvidia_driver_inventory"], str),
            "Invalid NVIDIA driver inventory")


def _tensor_model(state, expected, name):
    require(isinstance(state, dict) and state.keys() == expected.keys(), f"{name}: model state keys mismatch")
    for key, reference in expected.items():
        value = state[key]
        require(torch.is_tensor(value) and value.device.type == "cpu" and value.shape == reference.shape and value.dtype == reference.dtype,
                f"{name}: model shape/dtype mismatch at {key}")
        require(bool(torch.isfinite(value).all()), f"{name}: nonfinite model tensor {key}")
        if not value.is_floating_point():
            require(torch.equal(value, reference), f"{name}: fixed integer buffer changed at {key}")


def _optimizer_state(value, model, step, last_lr):
    require(isinstance(value, dict) and set(value) == {"state", "param_groups"}, "Invalid optimizer recovery state")
    groups = value["param_groups"]
    parameters = list(model.parameters())
    require(isinstance(groups, list) and len(groups) == 1, "Unexpected optimizer parameter groups")
    group = groups[0]
    require(group.get("params") == list(range(len(parameters))), "Optimizer parameter mapping mismatch")
    require(tuple(group.get("betas", ())) == (.9, .95) and group.get("weight_decay") == .1 and group.get("eps") == 1e-8,
            "Optimizer hyperparameters mismatch")
    require(all(group.get(key) is False for key in ("amsgrad", "maximize", "capturable", "differentiable")),
            "Changed AdamW behavior")
    close(group.get("lr"), last_lr, "Optimizer terminal learning rate")
    require(isinstance(value["state"], dict) and bool(value["state"]), "Missing trained AdamW moments")
    # These four source-pinned probe parameters never enter the LM loss graph.
    # All other parameter tensors receive gradients even when individual hard
    # routing choices or band-edge entries have numerically zero gradients.
    unused = ({f"payload_probe.{layer}.{part}" for layer in (0, 1) for part in ("weight", "bias")}
              if hasattr(model, "payload_probe") else
              {f"local.{head}.{part}" for head in ("keyhead", "valhead") for part in ("weight", "bias")})
    names = [name for name, _ in model.named_parameters()]
    require(unused <= set(names), "Unexpected frozen model's unused optimizer probes")
    expected_active = {index for index, name in enumerate(names) if name not in unused}
    require(set(value["state"]) == expected_active, "AdamW active-parameter state coverage mismatch")
    for index, entry in value["state"].items():
        require(type(index) is int and 0 <= index < len(parameters) and set(entry) == {"step", "exp_avg", "exp_avg_sq"},
                "Invalid AdamW parameter-state entry")
        counter = entry["step"]
        require(torch.is_tensor(counter) and counter.numel() == 1 and bool(torch.isfinite(counter).all()) and counter.item() == step,
                "AdamW step counter differs from consumed updates")
        for name in ("exp_avg", "exp_avg_sq"):
            tensor = entry[name]
            require(torch.is_tensor(tensor) and tensor.device.type == "cpu" and tensor.shape == parameters[index].shape and
                    tensor.dtype == torch.float32 and bool(torch.isfinite(tensor).all()), "Invalid AdamW moment tensor")
        require(bool((entry["exp_avg_sq"] >= 0).all()), "Negative AdamW second moment")


def _time_trace(raw, result, plan, identity_sha):
    events = [json.loads(line) for line in raw.splitlines() if line]
    require(bool(events) and events[0] == {"event": "initial_validation", "step": 0, "training_seconds": 0.0,
                                          "validation": result["initial_validation"]}, "Initial validation trace mismatch")
    cumulative, updates, seen_observations = 0.0, [], []
    for event in events[1:]:
        if event.get("event") == "update":
            require(len(seen_observations) < 3 and cumulative < BUDGETS[len(seen_observations)], "Update ran past an unrecorded endpoint")
            step = len(updates) + 1
            require(event.get("step") == step and event.get("targets") == step * 32 * 1024, "Update index/target trace mismatch")
            require(event.get("identity_sha256") == identity_sha and event.get("device") == "cuda" and
                    event.get("precision") == "fp32" and event.get("parameter_dtype") == "torch.float32", "Update numerical identity mismatch")
            close(event.get("training_started_seconds"), cumulative, "Update accumulated start time")
            duration = finite(event.get("update_seconds"), "update duration")
            require(duration > 0, "Nonpositive timed update")
            require(math.isclose(event.get("learning_rate"), independent_lr(cumulative), rel_tol=1e-12, abs_tol=1e-15),
                    "Applied learning rate differs from the independent time formula")
            finite(event.get("loss_nats"), "training loss")
            finite(event.get("gradient_norm"), "gradient norm")
            require(step <= len(plan) and event.get("batch_starts_sha256") == prefix_hash(plan[step - 1]), "Actual batch-start hash mismatch")
            cumulative += duration
            close(event.get("training_seconds"), cumulative, "Update duration cumulative sum")
            updates.append(event)
        elif event.get("event") == "endpoint":
            require(len(seen_observations) < 3 and bool(updates), "Unexpected endpoint trace")
            observation = result["observations"][len(seen_observations)]
            require(event == {"event": "endpoint", **observation}, "Endpoint trace/receipt disagreement")
            require(observation["budget_seconds"] == BUDGETS[len(seen_observations)], "Endpoint trace order mismatch")
            require(observation["step"] == len(updates), "Endpoint did not use the current terminal state")
            last = updates[-1]
            require(last["training_started_seconds"] < observation["budget_seconds"] <= cumulative,
                    "Endpoint is not the first complete crossing update")
            close(observation["training_seconds"], cumulative, "Endpoint actual clock")
            close(observation["last_update_seconds"], last["update_seconds"], "Endpoint crossing duration")
            close(observation["last_update_started_seconds"], last["training_started_seconds"], "Endpoint crossing start")
            close(observation["overshoot_seconds"], cumulative - observation["budget_seconds"], "Endpoint overshoot")
            require(0 <= observation["overshoot_seconds"] <= last["update_seconds"] + EPS, "Overshoot exceeds crossing update")
            require(observation["shared_step_with_previous_endpoint"] == bool(seen_observations and seen_observations[-1]["step"] == len(updates)),
                    "Shared endpoint-state flag mismatch")
            seen_observations.append(observation)
        else:
            raise ValueError("Unexpected event in timed training trace")
    require(len(updates) == result["step"] and len(seen_observations) == 3, "Incomplete update/endpoint trace")
    close(cumulative, result["training_seconds"], "Terminal duration cumulative sum")
    times = [event["training_seconds"] for event in updates]
    for observation in seen_observations:
        require(bisect_left(times, observation["budget_seconds"]) + 1 == observation["step"], "Endpoint skipped its first crossing")
    return updates


def validate_receipt(source, sources=None, label=None):
    sources = pinned_sources() if sources is None else sources
    reader = Receipt(source, label)
    try:
        raw = {name: reader.read(name) for name in FILES}
        hashes = {name: {"bytes": len(payload), "sha256": digest(payload)} for name, payload in raw.items()}
        run, progress, result = (json.loads(raw[name]) for name in ("run.json", "progress.json", "final.json"))
        identity = run.get("identity", {})
        require(identity.get("schema") == "cog-equal-time-identity-v1", "Wrong equal-time identity schema")
        config = identity.get("config", {})
        arm, seed = config.get("arm"), config.get("seed")
        require(arm in ARMS and type(seed) is int and seed in SEEDS, "Unexpected arm/seed")
        require(config == expected_config(arm, seed), "Configuration differs from the frozen 60-second pilot")
        require(identity.get("dataset") == EXPECTED_DATA, "Known pinned corpus identity mismatch")
        require(identity.get("sources") == sources, "Frozen scientific/runner/protocol source identity mismatch")
        require(identity.get("clock") == "synchronized_perf_counter", "Scientific receipt used a non-wall clock")
        environment_check(identity.get("environment"))
        identity_sha = digest(canonical(identity).encode())
        require(run.get("identity_sha256") == identity_sha, "Run identity digest mismatch")
        require(run.get("order_position") == ORDER.index((arm, seed)), "Frozen fit-order position mismatch")
        require(datetime.fromisoformat(run["started_utc"]).tzinfo is not None, "Missing UTC run start")
        metadata = run.get("dataset_manifest", {})
        require(metadata.get("schema") == "cog-walsh002-data-v1" and metadata.get("test_accessed") is False,
                "Dataset manifest schema/TEST policy mismatch")
        for key in ("dataset", "config", "revision", "encoding", "evidence_kind"):
            require(metadata.get(key) == EXPECTED_DATA[key], f"Dataset manifest {key} mismatch")
        require(set(metadata.get("splits", {})) == set(EXPECTED_SPLITS), "Dataset split mismatch")
        for split, expected in EXPECTED_SPLITS.items():
            require(all(metadata["splits"][split].get(k) == v for k, v in expected.items()), "Dataset byte hash/size mismatch")
        require(result.get("schema") == "cog-equal-time-result-v1" and result.get("status") == "complete", "Incomplete or wrong result schema")
        require(result.get("identity") == identity and result.get("identity_sha256") == identity_sha, "Result identity mismatch")
        for key in ("config", "dataset", "sources", "environment"):
            require(result.get(key) == identity[key], f"Result duplicated {key} mismatch")
        require((result.get("arm"), result.get("seed")) == (arm, seed), "Result fit key mismatch")
        require(result.get("evidence_kind") == "real_text" and result.get("test_accessed") is False, "Result evidence/TEST policy mismatch")
        step = result.get("step")
        require(type(step) is int and 0 < step <= 100000 and result.get("targets") == step * 32 * 1024, "Consumed step/target mismatch")
        score(result.get("initial_validation"), "Initial")
        observations = result.get("observations", [])
        require(len(observations) == 3 and tuple(o.get("budget_seconds") for o in observations) == BUDGETS, "Missing 15/30/60 endpoints")
        for observation in observations:
            score(observation.get("validation"), "Endpoint")
            require(observation.get("targets") == observation.get("step") * 32 * 1024, "Endpoint target count mismatch")
        require(result["step"] == observations[-1]["step"] and result["training_seconds"] == observations[-1]["training_seconds"],
                "Terminal result/endpoint mismatch")

        plan = np.load(io.BytesIO(raw["consumed_starts.npy"]), allow_pickle=False)
        generator = np.random.default_rng(seed + 100000)
        expected = generator.integers(0, EXPECTED_SPLITS["train"]["bytes"] - 1024, (step, 32), dtype=np.int64)
        require(plan.dtype == np.int64 and plan.shape == expected.shape and np.array_equal(plan, expected), "Actual saved sampler starts differ from the paired stream")
        require(result.get("sampler") == {"seed": seed + 100000, "train_length": EXPECTED_SPLITS["train"]["bytes"],
                "algorithm": "numpy.default_rng.PCG64 integers", "sample_file": "consumed_starts.npy"}, "Sampler identity mismatch")
        require(result.get("sample_file_sha256") == hashes["consumed_starts.npy"]["sha256"] and result.get("sample_sha256") == prefix_hash(plan),
                "Sample file/terminal prefix digest mismatch")
        for observation in observations:
            require(observation.get("sample_sha256") == prefix_hash(plan, observation["step"]), "Endpoint sample-prefix digest mismatch")
        updates = _time_trace(raw["metrics.jsonl"], result, plan, identity_sha)
        require(result.get("metrics_sha256") == hashes["metrics.jsonl"]["sha256"], "Result trace digest mismatch")
        require(result.get("latest_checkpoint_sha256") == hashes["latest.pt"]["sha256"] == progress.get("latest_sha256"), "Latest checkpoint file digest mismatch")
        latest = torch.load(io.BytesIO(raw["latest.pt"]), map_location="cpu", weights_only=True)
        require(latest.get("schema") == "cog-equal-time-checkpoint-v1" and latest.get("identity_sha256") == identity_sha, "Latest checkpoint identity mismatch")
        for key in ("step", "training_seconds", "initial_validation", "observations", "sample_sha256", "warmups", "sessions", "peak_training_allocated_bytes"):
            require(latest.get(key) == result.get(key), f"Latest checkpoint/result {key} mismatch")
        require(latest.get("sampler_state") == generator.bit_generator.state, "Terminal sampler RNG/cursor mismatch")
        require(latest.get("trace_bytes") == len(raw["metrics.jsonl"]) and latest.get("trace_sha256") == hashes["metrics.jsonl"]["sha256"],
                "Latest checkpoint trace byte count/digest mismatch")
        for key in ("last_update_started_seconds", "last_update_seconds"):
            require(latest.get(key) == observations[-1][key], f"Latest checkpoint {key} mismatch")
        models = importlib.import_module("models")
        require(Path(models.__file__).resolve() == HERE / "models.py", "Unexpected model module loaded")
        model = models.build_model(arm, seed, 17)
        expected_state = model.state_dict()
        _tensor_model(latest.get("model"), expected_state, "Latest")
        require(result.get("parameters") == models.parameter_breakdown(model), "Parameter count receipt mismatch")
        _optimizer_state(latest.get("optimizer"), model, step, updates[-1]["learning_rate"])
        rng = latest.get("rng", {})
        require(set(rng) == {"torch", "cuda"} and isinstance(rng["cuda"], list) and bool(rng["cuda"]), "Missing CPU/CUDA RNG recovery state")
        for state in [rng["torch"], *rng["cuda"]]:
            require(torch.is_tensor(state) and state.device.type == "cpu" and state.dtype == torch.uint8 and state.ndim == 1 and state.numel() > 0,
                    "Invalid saved RNG state")
        for observation in observations:
            name = f"endpoint-{observation['budget_seconds']:g}s.pt"
            require(observation.get("snapshot_file") == name and observation.get("snapshot_sha256") == hashes[name]["sha256"], "Endpoint snapshot name/digest mismatch")
            snapshot = torch.load(io.BytesIO(raw[name]), map_location="cpu", weights_only=True)
            require(snapshot.get("schema") == "cog-equal-time-snapshot-v1" and snapshot.get("identity_sha256") == identity_sha, "Endpoint snapshot identity mismatch")
            require(snapshot.get("observation") == {k: v for k, v in observation.items() if k != "snapshot_sha256"}, "Snapshot/receipt observation parity failed")
            _tensor_model(snapshot.get("model"), expected_state, name)
            if observation["budget_seconds"] == 60:
                require(all(torch.equal(snapshot["model"][k], latest["model"][k]) for k in expected_state), "Final snapshot/latest model disagreement")
        require(progress.get("step") == step and progress.get("training_seconds") == result["training_seconds"], "Progress step/clock mismatch")
        require(progress.get("phase_seconds") == result.get("phase_seconds") and progress.get("end_to_end_seconds") == result.get("end_to_end_seconds"),
                "Progress/result phase accounting mismatch")
        phases = result["phase_seconds"]
        require(set(phases) == {"setup_seconds", "warmup_seconds", "evaluation_seconds", "checkpoint_seconds", "logging_seconds"}, "Unknown phase accounting")
        for name, value in phases.items():
            finite(value, name)
            if name == "checkpoint_seconds":
                require(0 <= latest["phase_seconds"][name] <= value, "Checkpoint serialization phase accounting mismatch")
            else:
                require(latest["phase_seconds"][name] == value, "Checkpoint/result phase accounting mismatch")
        wall = finite(result.get("end_to_end_seconds"), "local end-to-end time")
        require(wall + EPS >= result["training_seconds"] + sum(phases.values()), "Local wall time is less than its timed phases")
        require(result.get("end_to_end_scope") == "local calls through checkpoint creation; excludes external persistence callback and idle pauses",
                "Changed local wall scope")
        warmups, sessions = result.get("warmups"), result.get("sessions")
        require(isinstance(warmups, list) and isinstance(sessions, list) and len(warmups) == len(sessions) >= 1, "Warmup/session recovery history mismatch")
        require(result.get("resumed") == (len(sessions) > 1), "Resume flag/history mismatch")
        for i, (warmup, session) in enumerate(zip(warmups, sessions)):
            require(warmup.get("updates") == 2 and warmup.get("target_presentations") == 65536 and warmup.get("restored_exactly") is True and
                    warmup.get("scientific_sampler_advanced") is False and warmup.get("resume_warmup") == (i > 0), "Disposable warmup contract mismatch")
            require(session.get("resumed") == (i > 0) and session.get("restored_step") == warmup.get("at_step") and
                    session.get("restored_training_seconds") == warmup.get("at_training_seconds"), "Warmup/session starting state mismatch")
            finite(warmup.get("optimizer_update_seconds"), "warmup optimizer time")
            if i == 0:
                require(warmup.get("at_step") == 0 and warmup.get("at_training_seconds") == 0, "Fit did not start fresh")
            else:
                require(any(o["step"] == warmup["at_step"] and o["training_seconds"] == warmup["at_training_seconds"] for o in observations),
                        "Resume did not use a committed time endpoint")
            start, end = (datetime.fromisoformat(session[k]) for k in ("started_utc", "ended_utc"))
            require(start.tzinfo is not None and end.tzinfo is not None and start <= end, "Invalid session UTC interval")
        require(sum(w["optimizer_update_seconds"] for w in warmups) <= phases["warmup_seconds"] + EPS, "Warmup operation/phase accounting mismatch")
        require(type(result.get("peak_training_allocated_bytes")) is int and 0 < result["peak_training_allocated_bytes"] <= identity["environment"]["gpu"]["total_memory_bytes"],
                "Invalid peak training memory receipt")
        return {"result": result, "plan": plan, "input": reader.label, "identity_sha256": identity_sha,
                "bundle_sha256": reader.bundle_sha256, "bundle_bytes": reader.bundle_bytes,
                "member_hashes": hashes, "run_started_utc": run["started_utc"],
                "verified_timed_updates": len(updates), "verified_endpoint_snapshots": 3,
                "unallocated_local_wall_seconds": wall - result["training_seconds"] - sum(phases.values())}
    finally:
        reader.close()


def _outer_evidence(payload, checked, analysis):
    require(payload.get("schema") == "cog-equal-time-gpu-panel-v1", "Wrong outer GPU evidence schema")
    require(payload.get("runner_commit") == RUNNER_COMMIT and payload.get("core_commit") == CORE_COMMIT and
            payload.get("protocol_sha256") == PROTOCOL_SHA256, "Outer source provenance mismatch")
    runner_files = {Path(k).name: v for k, v in payload.get("runner_files", {}).items()}
    require(runner_files.get("equal_compute.py") == RUNNER_SHA256, "Outer runner file pin mismatch")
    require(payload.get("actual_order") == [list(key) for key in ORDER], "Actual panel order differs from the frozen order")
    require(payload.get("completed_fits") == payload.get("expected_fits") == 15 and payload.get("failures") == [], "Outer panel is incomplete or has retained failures")
    records = {(r["arm"], r["seed"]): r for r in payload.get("results", [])}
    require(len(records) == len(payload.get("results", [])) == 15, "Outer results are incomplete or duplicated")
    bundles = {(r["arm"], r["seed"]): r for r in payload.get("bundles", [])}
    require(len(bundles) == len(payload.get("bundles", [])) == 15, "Outer bundle inventory is incomplete or duplicated")
    for item in checked:
        key = (item["result"]["arm"], item["result"]["seed"])
        require(records.get(key) == item["result"], "Outer result differs from inner final.json")
        require(bundles.get(key, {}).get("sha256") == item["bundle_sha256"] and bundles[key].get("bytes") == item["bundle_bytes"],
                "Outer/inner bundle size or SHA-256 mismatch")
    for field in ("by_budget", "paired_contrasts", "paired_gap_trajectories", "time_to_quality"):
        require(payload.get("analysis", {}).get(field) == analysis[field], f"Outer independently recalculated analysis {field} mismatch")
    require(payload["analysis"].get("paired_sampler_checks", {}).get("common_prefixes") == analysis["paired_sampler_checks"]["common_prefixes"],
            "Outer common sample-prefix analysis mismatch")
    replays = payload.get("replays")
    if replays is None:
        return {"present": False, "performed_by_this_cpu_verifier": False}
    replay_by_key = {(r["arm"], r["seed"], r["budget_seconds"]): r for r in replays}
    require(len(replay_by_key) == len(replays) == 45, "Outer GPU replay inventory is incomplete or duplicated")
    differences = []
    for item in checked:
        result = item["result"]
        for observation in result["observations"]:
            replay = replay_by_key[(result["arm"], result["seed"], observation["budget_seconds"])]
            require(replay.get("step") == observation["step"] and replay.get("snapshot_sha256") == observation["snapshot_sha256"] and
                    replay.get("recorded_bpb") == observation["validation"]["bpb"], "Outer GPU replay checkpoint identity mismatch")
            score(replay.get("validation"), "Supplied GPU replay")
            delta = abs(replay["validation"]["bpb"] - observation["validation"]["bpb"])
            close(replay.get("absolute_bpb_difference"), delta, "Supplied GPU replay difference")
            differences.append(delta)
    summary = payload.get("replay_summary", {})
    require(summary.get("count") == 45 and summary.get("exact_count") == sum(x == 0 for x in differences), "GPU replay summary count mismatch")
    close(summary.get("max_absolute_bpb_difference"), max(differences), "GPU replay maximum difference")
    tolerance = finite(summary.get("tolerance"), "GPU replay tolerance")
    require(max(differences) <= tolerance, "Supplied GPU replay exceeded its declared tolerance")
    return {"present": True, "performed_by_this_cpu_verifier": False, "count": 45,
            "exact_count": sum(x == 0 for x in differences), "max_absolute_bpb_difference": max(differences), "tolerance": tolerance}


def _serial_order_check(checked):
    starts = [datetime.fromisoformat(item["run_started_utc"]) for item in checked]
    ends = [datetime.fromisoformat(item["result"]["sessions"][-1]["ended_utc"]) for item in checked]
    require(all(a < b for a, b in zip(starts, starts[1:])), "Observed run starts contradict the frozen serial order")
    require(all(end <= next_start for end, next_start in zip(ends, starts[1:])), "Fit session intervals overlap despite the serial protocol")


def verify_panel(path):
    started = time.perf_counter()
    sources = pinned_sources()
    require(torch.get_default_dtype() == torch.float32, "CPU verifier requires the model's original float32 initialization dtype")
    torch.set_num_threads(2)
    path = Path(path)
    outer, payload = None, None
    input_sha, input_bytes = None, None
    checked = []
    try:
        if path.is_file():
            input_sha, input_bytes = file_hash(path), path.stat().st_size
            outer = zipfile.ZipFile(path)
            _zip_members(outer, OUTER_NAMES, MAX_OUTER_BYTES, "Outer panel")
            payload = json.loads(outer.read("gpu_evidence.json"))
            for arm, seed in ORDER:
                name = f"fits/{arm}-{seed}.zip"
                checked.append(validate_receipt(outer.read(name), sources, f"{path}!{name}"))
        else:
            require(path.is_dir(), "Panel input does not exist")
            parent = path / "fits" if (path / "fits").is_dir() else path
            if (path / "gpu_evidence.json").is_file():
                payload = json.loads((path / "gpu_evidence.json").read_text())
            allowed = {f"{arm}-{seed}{suffix}" for arm, seed in ORDER for suffix in ("", ".zip")}
            if parent == path:
                allowed |= {"gpu_evidence.json", "README.txt"}
            require(all(child.name in allowed for child in parent.iterdir()), "Unexpected artifact in directory panel; none may be silently dropped")
            for arm, seed in ORDER:
                candidates = [parent / f"{arm}-{seed}{suffix}" for suffix in (".zip", "")]
                candidates = [candidate for candidate in candidates if candidate.exists()]
                require(len(candidates) == 1, f"Missing or duplicated expected bundle {arm}/{seed}")
                source = candidates[0]
                checked.append(validate_receipt(source, sources))
        require({(item["result"]["arm"], item["result"]["seed"]) for item in checked} == set(ORDER), "Panel fit identity coverage mismatch")
        environments = {canonical(item["result"]["environment"]) for item in checked}
        require(len(environments) == 1, "Paired panel mixes GPU hardware or numerical environment")
        _serial_order_check(checked)
        analysis_module = importlib.import_module("analyze_equal_compute")
        require(Path(analysis_module.__file__).resolve() == HERE / "analyze_equal_compute.py", "Unexpected equal-time analysis module")
        plans = {(item["result"]["arm"], item["result"]["seed"]): item["plan"] for item in checked}
        analysis = analysis_module.summarize([item["result"] for item in checked], sample_plans=plans)
        supplied_replay = _outer_evidence(payload, checked, analysis) if payload is not None else {"present": False, "performed_by_this_cpu_verifier": False}
        public = [{k: v for k, v in item.items() if k not in ("plan", "result")} for item in checked]
        return {"schema": "cog-equal-time001-cpu-verification-v1", "valid_receipt_panel": True,
                "verification_kind": "CPU byte, schema, tensor and independently recomputed accounting consistency",
                "training_execution_reproduced": False, "gpu_inference_replayed_by_this_verifier": False,
                "verified_fits": 15, "verified_endpoint_model_snapshots": 45, "verified_terminal_resumable_checkpoints": 15,
                "verified_timed_updates": sum(item["verified_timed_updates"] for item in checked),
                "source_commit_references": {"core": CORE_COMMIT, "runner": RUNNER_COMMIT}, "source_pins": sources,
                "input": str(path), "input_sha256": input_sha, "input_bytes": input_bytes,
                "outer_gpu_evidence_cross_checked": payload is not None, "supplied_gpu_replay_evidence": supplied_replay,
                "environment": checked[0]["result"]["environment"],
                "verifier_environment": {"device": "cpu", "torch": str(torch.__version__), "numpy": str(np.__version__),
                                         "python": platform.python_version(), "threads": torch.get_num_threads()},
                "verifier_sha256": file_hash(Path(__file__)), "analyzer_sha256": file_hash(HERE / "analyze_equal_compute.py"),
                "verified_inputs": public, "analysis": analysis, "elapsed_seconds": time.perf_counter() - started,
                "limitations": [
                    "This program verifies preserved bytes and internal accounting; it does not independently reproduce the training execution.",
                    "Restricted CPU tensor loads check model keys, shapes, dtypes, finiteness and snapshot parity; they do not replay language scores.",
                    "Any supplied GPU replay record is cross-checked as external evidence, not performed by this CPU verifier.",
                    "Only final checkpoints contain retained optimizer/RNG recovery states; intermediate endpoints retain model snapshots for inference replay.",
                    "The comparison equalizes synchronized training-loop wall seconds, not FLOPs, energy, total lifecycle time or provider allocation.",
                    "Three seeds and a short development pilot do not establish semantic intelligence retention or universal architecture superiority.",
                ]}
    finally:
        if outer is not None:
            outer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Exact outer ZIP, or directory of 15 exported nine-member fit bundles/directories")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = verify_panel(args.input)
    except Exception as error:
        result = {"schema": "cog-equal-time001-cpu-verification-v1", "valid_receipt_panel": False,
                  "training_execution_reproduced": False, "gpu_inference_replayed_by_this_verifier": False,
                  "error_type": type(error).__name__, "error": str(error), "input": str(args.input),
                  "verifier_sha256": file_hash(Path(__file__))}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    raise SystemExit(0 if result["valid_receipt_panel"] else 1)


if __name__ == "__main__":
    main()
