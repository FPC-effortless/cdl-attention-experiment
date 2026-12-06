"""Matched-exposure, restartable development training on pinned real text.

The only public data loader is prepare_data(), which accesses train/validation.
Tests call run() with an explicitly labelled engineering fixture; those receipts
cannot be confused with language-quality evidence.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import time

import numpy as np
import torch
from torch.nn import functional as F

from data import DATASET, DATASET_CONFIG, ENCODING, file_sha256, prepare_data
from models import ARMS, build_model, parameter_breakdown


@dataclass(frozen=True)
class Config:
    arm: str
    seed: int = 17
    total_steps: int = 3072
    batch: int = 32
    seq: int = 1024
    lr: float = 3e-4
    threads: int = 2
    eval_every: int = 256
    device: str = "cuda"
    precision: str = "fp32"
    band: int = 17
    weight_decay: float = .1
    betas: tuple[float, float] = (.9, .95)


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _hash_json(value) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _atomic_json(path: Path, value):
    _atomic_write(path, lambda handle: handle.write((_canonical(value) + "\n").encode("utf-8")))


def _atomic_write(path: Path, writer):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(prefix="." + path.name, dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _source_manifest() -> dict[str, str]:
    here = Path(__file__).resolve().parent
    repo = here.parents[1]
    inherited = here.parent / "cog-geo-fusion" / "cog_geo_fusion_002"
    paths = [here / name for name in ("train.py", "data.py", "models.py", "test_models.py", "test_training.py")]
    paths += [inherited / "model.py", inherited / "fusion.py"]
    return {str(path.relative_to(repo)): file_sha256(path) for path in paths}


def _sync(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def make_sample_plan(length: int, config: Config) -> np.ndarray:
    """The complete, architecture-independent plan; horizon never changes."""
    if length <= config.seq:
        raise ValueError("Training split must be longer than the sequence length")
    generator = np.random.default_rng(config.seed + 100_000)
    return generator.integers(
        0, length - config.seq, size=(config.total_steps, config.batch), dtype=np.int64,
    )


def sample_hash(plan: np.ndarray, step: int | None = None) -> str:
    selected = plan if step is None else plan[:step]
    return hashlib.sha256(selected.astype("<i8", copy=False).tobytes()).hexdigest()


def windows(array: np.ndarray, starts: np.ndarray, seq: int, device: torch.device) -> torch.Tensor:
    indices = starts[:, None] + np.arange(seq + 1, dtype=np.int64)[None]
    return torch.from_numpy(np.asarray(array[indices], dtype=np.int64)).to(device)


@torch.inference_mode()
def evaluate(model, array: np.ndarray, seq: int, batch: int, device: torch.device) -> dict:
    """Score every adjacent-byte target exactly once, weighted by target count."""
    model.eval()
    full_windows = (len(array) - 1) // seq
    total_nll = 0.0
    targets = 0
    for start in range(0, full_windows, batch):
        offsets = np.arange(start, min(start + batch, full_windows), dtype=np.int64) * seq
        tokens = windows(array, offsets, seq, device)
        logits = model(tokens[:, :-1])
        total_nll += F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten(), reduction="sum").item()
        targets += tokens.shape[0] * seq
    offset = full_windows * seq
    if offset < len(array) - 1:
        tokens = torch.from_numpy(np.asarray(array[offset:], dtype=np.int64)).to(device)[None]
        logits = model(tokens[:, :-1])
        total_nll += F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten(), reduction="sum").item()
        targets += tokens.shape[1] - 1
    if targets != len(array) - 1 or targets < 1 or not math.isfinite(total_nll):
        raise ValueError("Validation target coverage or numerical check failed")
    return {"bpb": total_nll / targets / math.log(2), "targets": targets, "total_nll": total_nll}


def learning_rate(step: int, config: Config) -> float:
    warmup = min(512, max(1, config.total_steps // 10))
    cosine = .1 + .9 * (1 + math.cos(math.pi * (step - 1) / config.total_steps)) / 2
    return config.lr * min(1, step / warmup) * cosine


def _data_identity(arrays, meta):
    if set(arrays) != {"train", "validation"} or set(meta.get("splits", {})) != {"train", "validation"}:
        raise ValueError("Development accepts exactly train and validation; TEST is forbidden")
    if meta.get("test_accessed") is True:
        raise ValueError("Development metadata reports forbidden TEST access")
    fixture = meta.get("evidence_kind") == "engineering_fixture"
    if not fixture:
        if (meta.get("dataset"), meta.get("config"), meta.get("encoding")) != (DATASET, DATASET_CONFIG, ENCODING):
            raise ValueError("Production training requires the pinned WikiText encoding")
        revision = meta.get("revision", "")
        if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
            raise ValueError("Production training requires an exact dataset commit SHA")
    identity = {key: meta.get(key) for key in ("dataset", "config", "revision", "encoding", "evidence_kind")}
    identity["splits"] = {}
    for split in ("train", "validation"):
        array = arrays[split]
        if array.ndim != 1 or array.dtype != np.uint8 or not array.flags.c_contiguous or len(array) < 2:
            raise ValueError(f"Expected a nonempty contiguous uint8 stream for {split}")
        digest = hashlib.sha256(memoryview(array)).hexdigest()
        observed = {"bytes": len(array), "sha256": digest}
        if any(meta["splits"][split].get(k) != v for k, v in observed.items()):
            raise ValueError(f"Training data manifest mismatch: {split}")
        identity["splits"][split] = observed
    return identity


def _record(metrics_path: Path, event: dict):
    with metrics_path.open("a", encoding="utf-8") as handle:
        handle.write(_canonical(event) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    print(_canonical(event), flush=True)


def run(config: Config, arrays: dict, dataset_meta: dict, out_dir: str | Path,
        stop_after: int | None = None, checkpoint_callback=None) -> dict:
    """Train/resume to an absolute step within one immutable full-run horizon.

    stop_after does not change the optimizer schedule or sample plan.  A callback
    receives {step, files, latest, best, run, metrics, final?, out_dir}; all listed
    files already exist and may be copied to durable storage.  Callback failures
    propagate after a recoverable atomic local checkpoint has been written.
    """
    if config.arm not in ARMS or any(getattr(config, key) < 1 for key in ("total_steps", "batch", "seq", "threads", "eval_every")):
        raise ValueError("Invalid arm or nonpositive training configuration")
    if config.precision != "fp32" or config.lr <= 0 or config.weight_decay < 0:
        raise ValueError("This protocol requires fp32, positive learning rate and nonnegative weight decay")
    if config.device not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    if config.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested and is unavailable; no CPU fallback")
    stop = config.total_steps if stop_after is None else stop_after
    if not isinstance(stop, int) or not 0 <= stop <= config.total_steps:
        raise ValueError("stop_after must be an absolute step within the fixed horizon")
    device = torch.device(config.device)
    torch.set_num_threads(config.threads)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    identity = {
        "schema": "cog-walsh002-training-v1", "config": json.loads(_canonical(asdict(config))),
        "dataset": _data_identity(arrays, dataset_meta), "sources": _source_manifest(),
        "torch_version": str(torch.__version__), "numpy_version": str(np.__version__),
    }
    identity_sha = _hash_json(identity)
    plan = make_sample_plan(len(arrays["train"]), config)
    plan_sha = sample_hash(plan)
    out = Path(out_dir)
    existed = out.exists()
    if existed and not (out / "run.json").is_file():
        raise ValueError("Output directory exists without this experiment's run manifest")
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another trainer owns this run directory") from error
        # Recheck under the lock if another caller created the run first.
        existed = existed or (out / "run.json").exists()
        return _run_locked(config, arrays, dataset_meta, out, stop, checkpoint_callback,
                           device, identity, identity_sha, plan, plan_sha, existed)


def _run_locked(config, arrays, dataset_meta, out, stop, callback, device,
                identity, identity_sha, plan, plan_sha, resume):
    metrics_path = out / "metrics.jsonl"
    if resume:
        saved_run = json.loads((out / "run.json").read_text())
        if saved_run.get("identity_sha256") != identity_sha or saved_run.get("identity") != identity:
            raise ValueError("Resume blocked: configuration, dataset, numerical environment or source hashes changed")
        if not (out / "latest.pt").is_file():
            raise ValueError("Run has no recoverable latest checkpoint")
        checkpoint = torch.load(out / "latest.pt", map_location="cpu", weights_only=True)
        if checkpoint.get("identity_sha256") != identity_sha or checkpoint.get("sample_plan_sha256") != plan_sha:
            raise ValueError("Checkpoint identity or complete sample-plan hash mismatch")
        step = checkpoint["step"]
        if not isinstance(step, int) or not 0 <= step <= config.total_steps:
            raise ValueError("Checkpoint step is outside the fixed horizon")
        if checkpoint.get("sample_sha256") != sample_hash(plan, step):
            raise ValueError("Checkpoint sample-prefix hash mismatch")
        if step > stop:
            raise ValueError("stop_after precedes the restored step")
        if not metrics_path.exists() or metrics_path.stat().st_size < checkpoint["metrics_bytes"]:
            raise ValueError("Checkpoint metrics history is missing or truncated")
        history = metrics_path.read_bytes()[:checkpoint["metrics_bytes"]]
        history_sha = hashlib.sha256(history).hexdigest()
        if history_sha != checkpoint["metrics_sha256"]:
            raise ValueError("Checkpoint metrics history SHA-256 mismatch")
        with metrics_path.open("r+b") as handle:
            handle.truncate(checkpoint["metrics_bytes"])
        saved_plan = np.load(out / "sampler_starts.npy", allow_pickle=False, mmap_mode="r")
        if saved_plan.shape != plan.shape or saved_plan.dtype != plan.dtype or sample_hash(saved_plan) != plan_sha:
            raise ValueError("Saved sample-plan artifact mismatch")
    else:
        step = 0
        checkpoint = None
        try:
            git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=out, text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            git_sha = None
        run_record = {
            "identity": identity, "identity_sha256": identity_sha,
            "dataset_manifest": dataset_meta, "sample_plan_sha256": plan_sha,
            "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor() or platform.machine(),
            "platform": platform.platform(), "python": platform.python_version(), "git": git_sha,
            "full_horizon_targets": config.total_steps * config.batch * config.seq,
            "test_accessed": False,
        }
        _atomic_json(out / "run.json", run_record)
        _atomic_write(out / "sampler_starts.npy", lambda handle: np.save(handle, plan, allow_pickle=False))
    model = build_model(config.arm, config.seed, config.band).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, betas=config.betas, weight_decay=config.weight_decay)
    torch.manual_seed(config.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.seed)
    training_seconds = evaluation_seconds = checkpoint_seconds = 0.0
    peak_training_bytes = 0
    initial_validation = None
    current_validation = None
    best_validation = float("inf")
    best_step = 0
    best_model = None
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        torch.set_rng_state(checkpoint["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        training_seconds = checkpoint["training_seconds"]
        evaluation_seconds = checkpoint["evaluation_seconds"]
        checkpoint_seconds = checkpoint["checkpoint_seconds"]
        peak_training_bytes = checkpoint["peak_training_allocated_bytes"]
        initial_validation = checkpoint["initial_validation"]
        current_validation = checkpoint["current_validation"]
        best_validation, best_step, best_model = checkpoint["best_validation"], checkpoint["best_step"], checkpoint["best_model"]
        progress_path = out / "progress.json"
        if progress_path.is_file():
            progress = json.loads(progress_path.read_text())
            if progress.get("latest_sha256") == file_sha256(out / "latest.pt"):
                checkpoint_seconds = progress["checkpoint_seconds"]

    def validate(at_step):
        nonlocal evaluation_seconds, current_validation, best_validation, best_step, best_model
        _sync(device)
        start = time.perf_counter()
        current_validation = evaluate(model, arrays["validation"], config.seq, config.batch, device)
        _sync(device)
        evaluation_seconds += time.perf_counter() - start
        selection_eligible = at_step == 0 or at_step == config.total_steps or at_step % config.eval_every == 0
        if selection_eligible and current_validation["bpb"] < best_validation:
            best_validation, best_step = current_validation["bpb"], at_step
            best_model = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        _record(metrics_path, {"event": "validation", "step": at_step, "validation": current_validation,
                               "checkpoint_selection_eligible": selection_eligible,
                               "training_seconds": training_seconds, "evaluation_seconds": evaluation_seconds})
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

    def notify(at_step):
        if callback is None:
            return
        names = [name for name in ("run.json", "sampler_starts.npy", "metrics.jsonl", "latest.pt", "best.pt", "progress.json") if (out / name).is_file()]
        if (out / "final.json").is_file() and json.loads((out / "final.json").read_text()).get("step") == at_step:
            names.append("final.json")
        callback({"step": at_step, "out_dir": str(out), "files": [str(out / name) for name in names],
                  "latest": str(out / "latest.pt"), "best": str(out / "best.pt"),
                  "run": str(out / "run.json"), "metrics": str(metrics_path),
                  **({"final": str(out / "final.json")} if "final.json" in names else {})})

    def save(at_step):
        nonlocal checkpoint_seconds
        _sync(device)
        start = time.perf_counter()
        history = metrics_path.read_bytes()
        payload = {
            "schema": "cog-walsh002-checkpoint-v1", "identity_sha256": identity_sha,
            "step": at_step, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
            "sample_plan_sha256": plan_sha, "sample_sha256": sample_hash(plan, at_step),
            "training_seconds": training_seconds, "evaluation_seconds": evaluation_seconds,
            "checkpoint_seconds": checkpoint_seconds,
            "peak_training_allocated_bytes": peak_training_bytes,
            "initial_validation": initial_validation, "current_validation": current_validation,
            "best_validation": best_validation, "best_step": best_step, "best_model": best_model,
            "metrics_bytes": len(history), "metrics_sha256": hashlib.sha256(history).hexdigest(),
        }
        _atomic_write(out / "best.pt", lambda handle: torch.save({"model": best_model, "step": best_step,
                       "validation_bpb": best_validation, "identity_sha256": identity_sha}, handle))
        _atomic_write(out / "latest.pt", lambda handle: torch.save(payload, handle))
        checkpoint_seconds += time.perf_counter() - start
        _atomic_json(out / "progress.json", {"step": at_step, "latest_sha256": file_sha256(out / "latest.pt"),
                                             "checkpoint_seconds": checkpoint_seconds})

    if checkpoint is None:
        validate(0)
        initial_validation = dict(current_validation)
        save(0)
        if stop > 0:
            notify(0)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for step in range(step + 1, stop + 1):
        model.train()
        _sync(device)
        start = time.perf_counter()
        tokens = windows(arrays["train"], plan[step - 1], config.seq, device)
        rate = learning_rate(step, config)
        for group in optimizer.param_groups:
            group["lr"] = rate
        optimizer.zero_grad(set_to_none=True)
        logits = model(tokens[:, :-1])
        loss = F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten())
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f"Nonfinite loss at step {step}")
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        _sync(device)
        training_seconds += time.perf_counter() - start
        if device.type == "cuda":
            peak_training_bytes = max(peak_training_bytes, torch.cuda.max_memory_allocated(device))
        if step == 1 or step % 64 == 0 or step % config.eval_every == 0 or step == stop:
            _record(metrics_path, {"event": "train", "step": step, "targets": step * config.batch * config.seq,
                                   "train_bpb": float(loss.detach()) / math.log(2), "learning_rate": rate,
                                   "gradient_norm": float(gradient_norm), "training_seconds": training_seconds})
        if step % config.eval_every == 0 or step == stop:
            validate(step)
            save(step)
            if step < stop:
                notify(step)
    # At a zero-step call, retain the restored absolute step, not a loop default.
    completed = stop
    final = {
        "schema": "cog-walsh002-result-v1", "identity_sha256": identity_sha,
        "status": "complete" if completed == config.total_steps else "paused",
        "evidence_kind": dataset_meta.get("evidence_kind", "real_text"),
        "arm": config.arm, "seed": config.seed, "step": completed,
        "targets": completed * config.batch * config.seq,
        "full_horizon_targets": config.total_steps * config.batch * config.seq,
        "sample_sha256": sample_hash(plan, completed), "sample_plan_sha256": plan_sha,
        "initial_validation": initial_validation, "final_validation": current_validation,
        "validation_bpb": current_validation["bpb"], "best_validation_bpb": best_validation, "best_step": best_step,
        "training_seconds": training_seconds, "evaluation_seconds": evaluation_seconds,
        "checkpoint_seconds": checkpoint_seconds,
        "training_targets_per_second": completed * config.batch * config.seq / training_seconds if training_seconds else None,
        "peak_training_allocated_bytes": peak_training_bytes if device.type == "cuda" else None,
        "parameters": parameter_breakdown(model), "test_accessed": False,
        "latest_checkpoint_sha256": file_sha256(out / "latest.pt"),
        "best_checkpoint_sha256": file_sha256(out / "best.pt"),
    }
    _atomic_json(out / "final.json", final)
    notify(completed)
    print(_canonical(final), flush=True)
    return final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--total-steps", type=int, default=3072)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seq", type=int, default=1024)
    parser.add_argument("--eval-every", type=int, default=256)
    parser.add_argument("--stop-after", type=int)
    args = parser.parse_args()
    arrays, metadata = prepare_data(args.revision, args.cache_dir)
    config = Config(arm=args.arm, seed=args.seed, total_steps=args.total_steps, batch=args.batch,
                    seq=args.seq, eval_every=args.eval_every, device=args.device)
    run(config, arrays, metadata, args.out, args.stop_after)


if __name__ == "__main__":
    main()
