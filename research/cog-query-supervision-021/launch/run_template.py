"""Frozen Kaggle worker: inspect both T4s, calibrate both, then train paired shards."""
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path, PurePosixPath
import signal
import subprocess
import sys
import time
import zlib

# __COG021_EMBEDDED_PAYLOAD__


def digest(data):
    return hashlib.sha256(data).hexdigest()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)


def stop_process(process):
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=10)


def run_child(argv, cwd, output, timeout_seconds):
    output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    receipt = {"argv": argv, "started_at_utc": datetime.now(timezone.utc).isoformat(),
               "timeout_seconds": timeout_seconds, "status": "running"}
    atomic_json(output / "process.json", receipt)
    environment = os.environ.copy()
    environment.update({"PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                        "OPENBLAS_NUM_THREADS": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    with (output / "process.log").open("w") as log:
        process = subprocess.Popen(argv, cwd=cwd, env=environment, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        receipt["pid"] = process.pid
        try:
            process.wait(timeout=max(1, timeout_seconds))
            receipt.update(status="completed" if process.returncode == 0 else "failed",
                           returncode=process.returncode)
        except subprocess.TimeoutExpired:
            stop_process(process)
            receipt.update(status="timeout", returncode=process.returncode)
        except BaseException:
            stop_process(process)
            receipt.update(status="interrupted", returncode=process.returncode)
            raise
        finally:
            receipt["elapsed_seconds"] = time.monotonic() - start
            atomic_json(output / "process.json", receipt)
    return receipt


def unpack(root):
    payload = zlib.decompress(base64.b85decode(PAYLOAD_B85.encode()))
    if digest(payload) != JOB["payload_sha256"]:
        raise ValueError("Embedded payload digest mismatch")
    files = json.loads(payload)
    if set(files) != set(JOB["source_manifest"]["files"]):
        raise ValueError("Payload file set mismatch")
    root.mkdir(parents=True, exist_ok=False)
    for name, source in files.items():
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts or str(relative) != name:
            raise ValueError("Invalid frozen source path")
        raw = source.encode("utf-8")
        if digest(raw) != JOB["source_manifest"]["files"][name]:
            raise ValueError("Source member digest mismatch")
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)


def verify_calibration(record, shard, available_seconds):
    expected_device = "cuda:" + str(shard)
    if record.get("status") != "passed" or record.get("device") != expected_device:
        raise ValueError("CUDA calibration did not pass on the assigned GPU")
    if record.get("planned_fit_count") != 18 or record.get("training_steps") != 2700:
        raise ValueError("Calibration does not cover the frozen full shard")
    expected_jobs = JOB["matrix_shards"][shard]
    if (record.get("shard_index") != shard or record.get("shard_count") != 2
            or record.get("planned_jobs") != expected_jobs
            or record.get("source") != JOB["source_manifest"]["files"]):
        raise ValueError("Calibration does not match this exact frozen source and shard")
    if record.get("engineering_only") is not True or record.get("scientific_fit_count") != 0:
        raise ValueError("Calibration was not recorded as separate engineering work")
    families = record.get("families", {})
    if set(families) != set(JOB["study"]["families"]):
        raise ValueError("Calibration family coverage mismatch")
    for row in families.values():
        rate = row.get("seconds_per_update")
        if type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0:
            raise ValueError("Invalid measured CUDA update duration")
        if row.get("history_batch_size") != 32 or row.get("peak_allocated_bytes", 0) <= 0:
            raise ValueError("Full-shape CUDA calibration evidence missing")
        if row.get("warmup_updates") != 8 or row.get("timed_updates") != 24 or row.get("streaming_parity") is not True:
            raise ValueError("CUDA warmup/timing or streaming-parity evidence missing")
        for key in ("measured_evaluation_replay_profile_checkpoint_seconds",
                    "cpu_cuda_forward_max_abs_error", "cpu_cuda_gradient_max_abs_error"):
            value = row.get(key)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError("Finite measured CUDA parity/overhead evidence missing")
    required = record.get("conservative_required_seconds")
    estimate = record.get("estimated_training_seconds")
    overhead = record.get("estimated_evaluation_replay_profile_checkpoint_seconds")
    expected_training = sum(families[family]["seconds_per_update"] * 2700
                            for family, _, _ in expected_jobs)
    expected_overhead = sum(families[family]["measured_evaluation_replay_profile_checkpoint_seconds"]
                           for family, _, _ in expected_jobs)
    if (type(required) not in (int, float) or type(estimate) not in (int, float)
            or type(overhead) not in (int, float)
            or not math.isfinite(required) or not math.isfinite(estimate) or estimate <= 0
            or not math.isfinite(overhead) or overhead < 0
            or not math.isclose(estimate, expected_training, rel_tol=1e-10, abs_tol=1e-7)
            or not math.isclose(overhead, expected_overhead, rel_tol=1e-10, abs_tol=1e-7)
            or required + 1e-7 < 1.3 * (expected_training + expected_overhead) + 300
            or required > available_seconds):
        raise ValueError("Measured full-shard budget does not fit after reserve")
    return required


def main():
    started = time.monotonic()
    work = Path("/kaggle/working/cog_query_supervision_021")
    work.mkdir(parents=True, exist_ok=False)
    evidence, source = work / "evidence", work / "source"
    evidence.mkdir()
    status = {"schema": "cog021-execution-v1", "started_at_utc": datetime.now(timezone.utc).isoformat(),
              "status": "initializing", "job": JOB, "training_started": False}
    atomic_json(evidence / "execution.json", status)
    try:
        unpack(source)
        import torch
        if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
            raise RuntimeError("Two actual CUDA GPUs required; CPU fallback forbidden")
        names = [torch.cuda.get_device_name(i) for i in range(2)]
        if any("T4" not in name for name in names):
            raise RuntimeError("Actual accelerator differs from reviewed two-T4 allocation")
        runtime = {"torch": torch.__version__, "cuda": torch.version.cuda,
                   "gpu_names": names, "gpu_count": torch.cuda.device_count(),
                   "python": sys.version, "source_manifest_sha256": JOB["source_manifest_sha256"]}
        atomic_json(evidence / "runtime.json", runtime)
        sys.path.insert(0, str(source))
        specification = importlib.util.spec_from_file_location("cog021_frozen_train", source / "train.py")
        frozen_train = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(frozen_train)
        actual_shards = [[list(job) for job in frozen_train.grid(index, 2)] for index in range(2)]
        if actual_shards != JOB["matrix_shards"]:
            raise RuntimeError("Trainer grid differs from frozen launch matrix")
        # Child processes independently initialize their own assigned GPU/context.
        def command(shard, output, calibration, budget):
            result = [sys.executable, "train.py", "--output", str(output), "--device", f"cuda:{shard}",
                      "--shard-index", str(shard), "--shard-count", "2",
                      "--steps", "2700", "--batch-size", "32", "--budget-seconds", str(int(budget))]
            result += ["--calibrate"] if calibration else ["--matrix"]
            return result

        cap = JOB["calibration_phase_cap_seconds"]
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(run_child, command(i, evidence / f"calibration_{i}", True, cap),
                                   source, evidence / f"calibration_{i}", cap) for i in range(2)]
            calibration_processes = [future.result() for future in futures]
        if any(record["status"] != "completed" for record in calibration_processes):
            raise RuntimeError("A CUDA calibration process did not complete")
        available = JOB["provider_seconds"] - (time.monotonic() - started) - JOB["save_reserve_seconds"]
        calibrations = [json.loads((evidence / f"calibration_{i}" / "calibration.json").read_text())
                        for i in range(2)]
        required = [verify_calibration(record, i, available) for i, record in enumerate(calibrations)]
        atomic_json(evidence / "admission.json", {"status": "passed", "actual_cuda_calibration": True,
                    "required_seconds_by_shard": required, "remaining_process_budget_seconds": available,
                    "training_fits": 36, "calibration_updates_are_scientific_fits": False})
        status.update(status="training", training_started=True)
        atomic_json(evidence / "execution.json", status)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(run_child, command(i, evidence / f"shard_{i}", False, available - 15),
                                   source, evidence / f"shard_{i}", available) for i in range(2)]
            training_processes = [future.result() for future in futures]
        status["shard_processes"] = training_processes
        status["status"] = "processes_completed" if all(row["status"] == "completed" for row in training_processes) else "incomplete"
        status["qualification"] = "UNASSESSED; complete per-fit receipts and independent result validation still required"
    except Exception as error:
        status.update(status="blocked" if not status["training_started"] else "failed",
                      error_type=type(error).__name__, error_message=str(error))
    finally:
        status["elapsed_seconds"] = time.monotonic() - started
        atomic_json(evidence / "execution.json", status)
        hashes = {str(path.relative_to(work)): digest(path.read_bytes())
                  for path in sorted(work.rglob("*")) if path.is_file()}
        atomic_json(work / "EVIDENCE_SHA256.json", hashes)
        print(json.dumps({"status": status["status"], "training_started": status["training_started"],
                          "elapsed_seconds": status["elapsed_seconds"]}))
    if status["status"] != "processes_completed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
