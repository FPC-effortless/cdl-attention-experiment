"""COG-EQUAL-TIME-001: synchronized training-time budgets, never inferred FLOPs.

This additive runner imports the frozen 002 model/data/evaluation implementation.
The scientific clock includes sampling, gathering, transfer, forward/backward,
gradient clipping and AdamW. Validation, durable logging, two disposable warmup
updates and checkpoint serialization are separate costs. A paused endpoint can
resume; uncommitted work after a crash is rejected instead of silently refunded.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import torch
from torch.nn import functional as F

from data import file_sha256
from models import build_model, parameter_breakdown
from train import (_atomic_json, _atomic_write, _canonical, _data_identity,
                   _hash_json, _source_manifest, _sync, evaluate, sample_hash, windows)


PRIMARY_ARMS = ("native", "walsh", "band", "dense_small", "transformer")
ORDER = (("native", 17), ("walsh", 17), ("band", 17), ("dense_small", 17), ("transformer", 17),
         ("transformer", 29), ("walsh", 29), ("dense_small", 29), ("native", 29), ("band", 29),
         ("band", 43), ("dense_small", 43), ("transformer", 43), ("native", 43), ("walsh", 43))
MODEL_COMMIT = "b5bd460557a90f577e7da2d42071e74a27303d14"
MANIFEST_SHA256 = "7a1d6d3cd68106262997468f7ba7aa93f79f6731d60aaa8da5adc74b446b5a54"
PROTOCOL_SHA256 = "7e6d2e3f7e73c097a29c6d7d18f3470313c489c11e1692d4d0706518b1b1e676"
DATA_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
CORPUS = {
    "train": {"bytes": 541096899, "sha256": "41804ed6e092c369f049a4a29114eea709e848b076cbb716d7a14e6945c336c1"},
    "validation": {"bytes": 1148008, "sha256": "a42356f6a8ff1d25daf25ec9db49e10a537c265581b61c74604bb63231dee719"},
}


@dataclass(frozen=True)
class EqualComputeConfig:
    arm: str
    seed: int = 17
    total_seconds: float = 60.0
    endpoints: tuple[float, ...] = (15.0, 30.0, 60.0)
    batch: int = 32
    seq: int = 1024
    lr: float = 3e-4
    warmup_fraction: float = .1
    warmup_floor: float = .01
    final_lr_fraction: float = .1
    warmup_updates: int = 2
    threads: int = 2
    device: str = "cuda"
    precision: str = "fp32"
    band: int = 17
    weight_decay: float = .1
    betas: tuple[float, float] = (.9, .95)
    max_steps: int = 100_000


Config = EqualComputeConfig


def learning_rate(training_seconds: float, config: EqualComputeConfig) -> float:
    """Published schedule evaluated at the start of the completed update."""
    fraction = min(1.0, max(0.0, training_seconds / config.total_seconds))
    if fraction <= config.warmup_fraction:
        return config.lr * max(config.warmup_floor, fraction / config.warmup_fraction)
    decay = (fraction - config.warmup_fraction) / (1 - config.warmup_fraction)
    return config.lr * (config.final_lr_fraction + (1 - config.final_lr_fraction) *
                        (1 + math.cos(math.pi * decay)) / 2)


def source_identity() -> dict:
    here = Path(__file__).resolve().parent
    repo = here.parents[1]
    manifest = here / "SOURCE_MANIFEST.json"
    protocol = here / "EQUAL_COMPUTE_PROTOCOL.md"
    if file_sha256(manifest) != MANIFEST_SHA256 or file_sha256(protocol) != PROTOCOL_SHA256:
        raise ValueError("Frozen model manifest or equal-time protocol hash changed")
    for name, expected in json.loads(manifest.read_text())["files"].items():
        path = repo / name
        if path.stat().st_size != expected["bytes"] or file_sha256(path) != expected["sha256"]:
            raise ValueError(f"Frozen source mismatch: {name}")
    return {"model_commit": MODEL_COMMIT, "model_manifest_sha256": MANIFEST_SHA256,
            "protocol_sha256": PROTOCOL_SHA256, "frozen_training_dependencies": _source_manifest(),
            "equal_compute_sha256": file_sha256(Path(__file__))}


def _environment(device: torch.device) -> dict:
    result = {"torch": str(torch.__version__), "numpy": str(np.__version__),
              "python": platform.python_version(), "platform": platform.platform(),
              "cuda_runtime": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
              "device": str(device), "precision": "fp32", "tf32": False,
              "default_dtype": str(torch.get_default_dtype()), "autocast_enabled": torch.is_autocast_enabled(device.type),
              "deterministic_algorithms": True, "threads": torch.get_num_threads()}
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        result["gpu"] = {"name": properties.name, "capability": list(torch.cuda.get_device_capability(device)),
                         "total_memory_bytes": properties.total_memory,
                         "index": torch.cuda.current_device(), "uuid": str(getattr(properties, "uuid", "unavailable"))}
        try:
            result["nvidia_driver_inventory"] = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,uuid,driver_version,name", "--format=csv,noheader"],
                text=True, timeout=5, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.SubprocessError):
            result["nvidia_driver_inventory"] = None
    else:
        result["cpu"] = platform.processor() or platform.machine()
    return result


def _rng_state(device):
    return {"torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else []}


def _restore_rng(state, device):
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state_all(state["cuda"])


def _equal_state(left, right):
    if torch.is_tensor(left):
        return torch.equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_equal_state(left[k], right[k]) for k in left)
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(_equal_state(a, b) for a, b in zip(left, right))
    return left == right


def _update(model, optimizer, array, starts, config, device, rate):
    tokens = windows(array, starts, config.seq, device)
    for group in optimizer.param_groups:
        group["lr"] = rate
    optimizer.zero_grad(set_to_none=True)
    logits = model(tokens[:, :-1])
    loss = F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten())
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError("Nonfinite training loss")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return loss.detach(), norm.detach()


def _warmup(model, optimizer, generator, arrays, config, device):
    """Restore entry weights/moments/RNG exactly; scientific sampler is untouched."""
    saved_model = deepcopy(model.state_dict())
    saved_optimizer = deepcopy(optimizer.state_dict())
    saved_rng = _rng_state(device)
    sampler_state = deepcopy(generator.bit_generator.state)
    shadow = np.random.default_rng()
    shadow.bit_generator.state = deepcopy(sampler_state)
    model.train()
    _sync(device)
    start = time.perf_counter()
    for _ in range(config.warmup_updates):
        starts = shadow.integers(0, len(arrays["train"]) - config.seq, config.batch, dtype=np.int64)
        _update(model, optimizer, arrays["train"], starts, config, device, config.lr)
    _sync(device)
    update_seconds = time.perf_counter() - start
    model.load_state_dict(saved_model)
    optimizer.load_state_dict(saved_optimizer)
    optimizer.zero_grad(set_to_none=True)
    _restore_rng(saved_rng, device)
    if not (_equal_state(saved_model, model.state_dict()) and
            _equal_state(saved_optimizer, optimizer.state_dict()) and
            _equal_state(saved_rng, _rng_state(device)) and
            generator.bit_generator.state == sampler_state):
        raise RuntimeError("Disposable warmup failed state-restoration verification")
    _sync(device)
    return {"updates": config.warmup_updates, "target_presentations": config.warmup_updates * config.batch * config.seq,
            "optimizer_update_seconds": update_seconds, "restored_exactly": True,
            "scientific_sampler_advanced": False}


def _validate_config(config, fixture, stop_at, synthetic_clock):
    numeric = (config.total_seconds, config.lr, config.warmup_fraction, config.warmup_floor, config.final_lr_fraction)
    if not all(math.isfinite(x) and x > 0 for x in numeric):
        raise ValueError("Time horizon and learning-rate configuration must be finite and positive")
    if config.arm not in PRIMARY_ARMS or config.device not in ("cpu", "cuda") or config.precision != "fp32":
        raise ValueError("Equal-time runner requires a primary arm and fp32 cpu/cuda device")
    if any(not isinstance(x, int) or x < 1 for x in (config.batch, config.seq, config.threads, config.max_steps)):
        raise ValueError("Batch, sequence, threads and step guard must be positive integers")
    if not 0 < config.warmup_fraction < 1 or not 0 < config.warmup_floor <= 1 or not 0 < config.final_lr_fraction <= 1:
        raise ValueError("Learning-rate fractions are invalid")
    endpoints = tuple(config.endpoints)
    if (not endpoints or any(not math.isfinite(x) or x <= 0 for x in endpoints) or
            tuple(sorted(set(endpoints))) != endpoints or endpoints[-1] != config.total_seconds):
        raise ValueError("Endpoints must be increasing, unique and end at the fixed final horizon")
    stop = config.total_seconds if stop_at is None else stop_at
    if stop not in endpoints:
        raise ValueError("stop_at must be one of the predeclared time endpoints")
    if config.warmup_updates != 2:
        raise ValueError("Exactly two disposable warmup updates are required")
    if not fixture:
        expected = asdict(EqualComputeConfig(config.arm, config.seed))
        if _canonical(asdict(config)) != _canonical(expected) or config.seed not in (17, 29, 43):
            raise ValueError("Scientific runs require the complete frozen 60-second CUDA configuration")
        if synthetic_clock:
            raise ValueError("Synthetic timing is restricted to engineering fixtures")
    if config.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested and is unavailable; no CPU fallback")
    return float(stop)


def run(config: EqualComputeConfig, arrays: dict, dataset_meta: dict, out_dir: str | Path,
        stop_at: float | None = None, checkpoint_callback=None, *, _training_clock=None) -> dict:
    """Train fresh or resume a committed endpoint using the unchanged final clock.

    ``stop_at`` is an absolute declared boundary, never a schedule reset. The
    callback receives {step, budget_seconds, out_dir, files, latest, result} after
    each locally committed boundary. Callback/export latency is outside the
    reported local end-to-end wall scope. A test-only clock may be supplied only
    with explicit engineering-fixture data; its receipts say so.
    """
    entered = time.perf_counter()
    fixture = dataset_meta.get("evidence_kind") == "engineering_fixture"
    stop = _validate_config(config, fixture, stop_at, _training_clock is not None)
    device = torch.device(config.device)
    if torch.get_default_dtype() != torch.float32:
        raise ValueError("FP32 protocol requires torch.float32 as the default dtype before seeded initialization")
    if torch.is_autocast_enabled(device.type):
        raise ValueError("FP32 protocol forbids active autocast")
    torch.set_num_threads(config.threads)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    corpus = _data_identity(arrays, dataset_meta)
    if len(arrays["train"]) <= config.seq:
        raise ValueError("Training stream must exceed the context length")
    if not fixture and (corpus["revision"] != DATA_REVISION or corpus["splits"] != CORPUS):
        raise ValueError("Scientific run corpus is not the verified pinned WikiText byte stream")
    identity = {"schema": "cog-equal-time-identity-v1", "config": json.loads(_canonical(asdict(config))),
                "dataset": corpus, "sources": source_identity(), "environment": _environment(device),
                "clock": "engineering_synthetic_clock" if _training_clock else "synchronized_perf_counter"}
    out = Path(out_dir)
    if out.exists() and not (out / "run.json").is_file():
        raise ValueError("Output directory exists without this experiment's run manifest")
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another trainer owns this run directory") from error
        return _run_locked(config, arrays, dataset_meta, out, stop, checkpoint_callback,
                           device, identity, entered, _training_clock or time.perf_counter)


def _run_locked(config, arrays, meta, out, stop, callback, device, identity, entered, clock):
    identity_sha = _hash_json(identity)
    trace = out / "metrics.jsonl"
    marker = out / "active_update.json"
    checkpoint = None
    if (out / "run.json").is_file():
        saved = json.loads((out / "run.json").read_text())
        if saved.get("identity") != identity or saved.get("identity_sha256") != identity_sha:
            raise ValueError("Resume blocked: configuration, source, corpus, device or numerical environment changed")
        if marker.exists():
            raise ValueError("Resume blocked: interrupted update may have spent uncommitted compute")
        progress = json.loads((out / "progress.json").read_text())
        if file_sha256(out / "latest.pt") != progress["latest_sha256"]:
            raise ValueError("Resume blocked: latest checkpoint SHA-256 mismatch")
        checkpoint = torch.load(out / "latest.pt", map_location="cpu", weights_only=True)
        if checkpoint.get("identity_sha256") != identity_sha or checkpoint.get("schema") != "cog-equal-time-checkpoint-v1":
            raise ValueError("Resume blocked: checkpoint identity mismatch")
        if (not trace.is_file() or trace.stat().st_size != checkpoint["trace_bytes"] or
                file_sha256(trace) != checkpoint["trace_sha256"]):
            raise ValueError("Resume blocked: trace corruption or uncommitted timed work; no compute refund")
        consumed = np.load(out / "consumed_starts.npy", allow_pickle=False)
        step = checkpoint["step"]
        if (consumed.dtype != np.dtype("int64") or consumed.shape != (step, config.batch) or
                sample_hash(consumed) != checkpoint["sample_sha256"]):
            raise ValueError("Resume blocked: consumed sample stream mismatch")
        check_rng = np.random.default_rng(config.seed + 100_000)
        expected = check_rng.integers(0, len(arrays["train"]) - config.seq, (step, config.batch), dtype=np.int64)
        if not np.array_equal(expected, consumed) or check_rng.bit_generator.state != checkpoint["sampler_state"]:
            raise ValueError("Resume blocked: sampler state is not the declared paired stream")
        for observation in checkpoint["observations"]:
            if file_sha256(out / observation["snapshot_file"]) != observation["snapshot_sha256"]:
                raise ValueError("Resume blocked: endpoint snapshot hash mismatch")
        if checkpoint["observations"] and checkpoint["observations"][-1]["budget_seconds"] > stop:
            raise ValueError("stop_at precedes an already committed endpoint")
    else:
        _atomic_json(out / "run.json", {"identity": identity, "identity_sha256": identity_sha,
                     "dataset_manifest": meta, "started_utc": datetime.now(timezone.utc).isoformat(),
                     "order_position": ORDER.index((config.arm, config.seed)) if (config.arm, config.seed) in ORDER else None})
        consumed = np.empty((0, config.batch), dtype=np.int64)
        step = 0

    model = build_model(config.arm, config.seed, config.band).to(device)
    if any(value.is_floating_point() and value.dtype != torch.float32 for value in model.state_dict().values()):
        raise ValueError("FP32 protocol found a non-float32 model parameter or buffer")
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, betas=config.betas, weight_decay=config.weight_decay)
    torch.manual_seed(config.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.seed)
    generator = np.random.default_rng(config.seed + 100_000)
    rows = list(consumed)
    training_seconds = 0.0
    last_before = last_duration = 0.0
    phases = {key: 0.0 for key in ("setup_seconds", "warmup_seconds", "evaluation_seconds", "checkpoint_seconds", "logging_seconds")}
    prior_wall = 0.0
    callback_seconds = 0.0
    observations, warmups, sessions = [], [], []
    initial_validation = None
    peak = 0
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        _restore_rng(checkpoint["rng"], device)
        generator.bit_generator.state = checkpoint["sampler_state"]
        training_seconds = checkpoint["training_seconds"]
        last_before, last_duration = checkpoint["last_update_started_seconds"], checkpoint["last_update_seconds"]
        observations, warmups, sessions = checkpoint["observations"], checkpoint["warmups"], checkpoint["sessions"]
        phases = deepcopy(progress["phase_seconds"])
        prior_wall = progress["end_to_end_seconds"]
        initial_validation = checkpoint["initial_validation"]
        peak = checkpoint["peak_training_allocated_bytes"]
    phases["setup_seconds"] += time.perf_counter() - entered
    session = {"started_utc": datetime.now(timezone.utc).isoformat(), "restored_step": step,
               "restored_training_seconds": training_seconds, "resumed": checkpoint is not None}
    sessions.append(session)
    print(_canonical({"event": "fit_start", "arm": config.arm, "seed": config.seed,
                      "step": step, "stop_at": stop, "identity_sha256": identity_sha}), flush=True)

    def log(event):
        start = time.perf_counter()
        with trace.open("a", encoding="utf-8") as handle:
            handle.write(_canonical(event) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        phases["logging_seconds"] += time.perf_counter() - start

    def validate():
        _sync(device)
        start = time.perf_counter()
        result = evaluate(model, arrays["validation"], config.seq, config.batch, device)
        _sync(device)
        phases["evaluation_seconds"] += time.perf_counter() - start
        return result

    def starts_array():
        return np.asarray(rows, dtype=np.int64).reshape(step, config.batch)

    def save():
        start = time.perf_counter()
        plan = starts_array()
        _atomic_write(out / "consumed_starts.npy", lambda handle: np.save(handle, plan, allow_pickle=False))
        payload = {"schema": "cog-equal-time-checkpoint-v1", "identity_sha256": identity_sha,
                   "model": model.state_dict(), "optimizer": optimizer.state_dict(), "rng": _rng_state(device),
                   "sampler_state": generator.bit_generator.state, "sample_sha256": sample_hash(plan),
                   "step": step, "training_seconds": training_seconds,
                   "last_update_started_seconds": last_before, "last_update_seconds": last_duration,
                   "initial_validation": initial_validation, "observations": observations,
                   "phase_seconds": phases, "warmups": warmups, "sessions": sessions,
                   "peak_training_allocated_bytes": peak, "trace_bytes": trace.stat().st_size,
                   "trace_sha256": file_sha256(trace)}
        _atomic_write(out / "latest.pt", lambda handle: torch.save(payload, handle))
        phases["checkpoint_seconds"] += time.perf_counter() - start
        progress = {"step": step, "training_seconds": training_seconds,
                    "latest_sha256": file_sha256(out / "latest.pt"), "phase_seconds": dict(phases),
                    "end_to_end_seconds": prior_wall + time.perf_counter() - entered - callback_seconds}
        _atomic_json(out / "progress.json", progress)
        return progress

    def result(progress):
        final = {"schema": "cog-equal-time-result-v1", "identity_sha256": identity_sha, "identity": identity,
                 "status": "complete" if observations and observations[-1]["budget_seconds"] == config.total_seconds else "partial",
                 "evidence_kind": meta.get("evidence_kind", "real_text"), "arm": config.arm, "seed": config.seed,
                 "config": identity["config"], "dataset": identity["dataset"], "sources": identity["sources"],
                 "environment": identity["environment"], "step": step, "targets": step * config.batch * config.seq,
                 "training_seconds": training_seconds, "initial_validation": initial_validation,
                 "observations": observations, "sample_sha256": sample_hash(starts_array()),
                 "sampler": {"seed": config.seed + 100_000, "train_length": len(arrays["train"]),
                             "algorithm": "numpy.default_rng.PCG64 integers", "sample_file": "consumed_starts.npy"},
                 "sample_file_sha256": file_sha256(out / "consumed_starts.npy"),
                 "phase_seconds": dict(phases), "end_to_end_seconds": progress["end_to_end_seconds"],
                 "end_to_end_scope": "local calls through checkpoint creation; excludes external persistence callback and idle pauses",
                 "warmups": warmups, "sessions": sessions, "resumed": len(sessions) > 1,
                 "peak_training_allocated_bytes": peak if device.type == "cuda" else None,
                 "parameters": parameter_breakdown(model), "test_accessed": False,
                 "latest_checkpoint_sha256": progress["latest_sha256"], "metrics_sha256": file_sha256(trace)}
        _atomic_json(out / "final.json", final)
        return final

    pending = [endpoint for endpoint in config.endpoints
               if endpoint <= stop and endpoint not in {o["budget_seconds"] for o in observations}]
    if not pending:
        # A completed endpoint is a read/verification operation, with no extra warmup.
        sessions.pop()
        phases = deepcopy(progress["phase_seconds"])
        return result(progress)
    start = time.perf_counter()
    warmup = _warmup(model, optimizer, generator, arrays, config, device)
    phases["warmup_seconds"] += time.perf_counter() - start
    warmup.update({"at_step": step, "at_training_seconds": training_seconds, "resume_warmup": checkpoint is not None})
    warmups.append(warmup)
    if initial_validation is None:
        initial_validation = validate()
        log({"event": "initial_validation", "step": 0, "training_seconds": 0.0, "validation": initial_validation})
        save()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    try:
        for endpoint in pending:
            while training_seconds < endpoint:
                if step >= config.max_steps:
                    raise RuntimeError("Maximum-step guard reached before the time budget; fit is incomplete")
                log_start = time.perf_counter()
                _atomic_json(marker, {"next_step": step + 1, "training_seconds": training_seconds, "identity_sha256": identity_sha})
                phases["logging_seconds"] += time.perf_counter() - log_start
                model.train()
                _sync(device)
                before = clock()
                starts = generator.integers(0, len(arrays["train"]) - config.seq, config.batch, dtype=np.int64)
                rate = learning_rate(training_seconds, config)
                loss, norm = _update(model, optimizer, arrays["train"], starts, config, device, rate)
                _sync(device)
                duration = clock() - before
                if not math.isfinite(duration) or duration <= 0:
                    raise RuntimeError("Training clock did not return a positive finite duration")
                last_before, last_duration = training_seconds, duration
                training_seconds += duration
                step += 1
                rows.append(starts)
                if device.type == "cuda":
                    peak = max(peak, torch.cuda.max_memory_allocated(device))
                log({"event": "update", "step": step, "training_started_seconds": last_before,
                     "training_seconds": training_seconds, "update_seconds": duration, "learning_rate": rate,
                     "loss_nats": float(loss), "gradient_norm": float(norm), "targets": step * config.batch * config.seq,
                     "batch_starts_sha256": sample_hash(starts), "identity_sha256": identity_sha,
                     "device": str(device), "precision": config.precision, "parameter_dtype": "torch.float32"})
                marker.unlink()
            overshoot = training_seconds - endpoint
            if not (last_before < endpoint <= training_seconds and 0 <= overshoot <= last_duration + 1e-9):
                raise RuntimeError("Endpoint was not the first complete update crossing its time boundary")
            validation = validate()
            snapshot_name = f"endpoint-{endpoint:g}s.pt"
            observation = {"budget_seconds": endpoint, "training_seconds": training_seconds, "step": step,
                           "targets": step * config.batch * config.seq, "validation": validation,
                           "overshoot_seconds": overshoot, "last_update_seconds": last_duration,
                           "last_update_started_seconds": last_before, "sample_sha256": sample_hash(starts_array()),
                           "snapshot_file": snapshot_name, "shared_step_with_previous_endpoint": bool(observations and observations[-1]["step"] == step)}
            start = time.perf_counter()
            _atomic_write(out / snapshot_name, lambda handle: torch.save(
                {"schema": "cog-equal-time-snapshot-v1", "identity_sha256": identity_sha,
                 "model": model.state_dict(), "observation": observation}, handle))
            observation["snapshot_sha256"] = file_sha256(out / snapshot_name)
            phases["checkpoint_seconds"] += time.perf_counter() - start
            observations.append(observation)
            log({"event": "endpoint", **observation})
            session["ended_utc"] = datetime.now(timezone.utc).isoformat()
            progress = save()
            final = result(progress)
            print(_canonical({"event": "endpoint", "arm": config.arm, "seed": config.seed, **observation}), flush=True)
            if callback is not None:
                files = [str(path) for path in sorted(out.iterdir()) if path.is_file() and not path.name.startswith(".")]
                callback_start = time.perf_counter()
                callback({"step": step, "budget_seconds": endpoint, "out_dir": str(out), "files": files,
                          "latest": str(out / "latest.pt"), "result": str(out / "final.json")})
                callback_seconds += time.perf_counter() - callback_start
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
    except Exception as error:
        _atomic_json(out / "failure.json", {"status": "failed", "identity_sha256": identity_sha,
                     "arm": config.arm, "seed": config.seed, "step": step, "training_seconds": training_seconds,
                     "error_type": type(error).__name__, "message": str(error),
                     "uncommitted_update_marker": marker.exists(), "recorded_utc": datetime.now(timezone.utc).isoformat()})
        raise
    print(_canonical({"event": "fit_end", "arm": config.arm, "seed": config.seed,
                      "status": final["status"], "step": step, "training_seconds": training_seconds}), flush=True)
    return final
