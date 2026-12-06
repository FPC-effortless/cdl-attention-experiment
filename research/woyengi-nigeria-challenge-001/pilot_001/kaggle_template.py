"""Self-contained Nigeria Challenge worker; no credentials or private source inputs."""
from __future__ import annotations
import base64
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import tempfile
import time
import zipfile
import zlib

# __NIGERIA_PILOT_PAYLOAD__

START = time.monotonic()
ROOT = Path("/kaggle/working/nigeria_pilot_001")
DEADLINE = START + JOB["provider_seconds"] - JOB["save_reserve_seconds"]
OWNED = {}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def process_snapshot():
    table = {}
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            tail = (p / "stat").read_text().rsplit(")", 1)[1].split()
            table[int(p.name)] = (int(tail[1]), tail[19], tail[0])
        except (OSError, ValueError, IndexError):
            pass
    return table


def track_descendants():
    table = process_snapshot()
    changed = True
    while changed:
        changed = False
        for pid, (parent, birth, state) in table.items():
            if pid not in OWNED and parent in OWNED and table.get(parent, (None,))[1:2] == (OWNED[parent],):
                OWNED[pid] = birth
                changed = True
    return table


def cleanup_owned():
    # run_baseline creates a separate worker session: track PIDs/start times,
    # rather than assuming one process-group kill reaches every descendant.
    for sig, grace in ((signal.SIGTERM, 1.0), (signal.SIGKILL, 4.0)):
        end = time.monotonic() + grace
        while True:
            table = track_descendants()
            live = [(pid, birth) for pid, birth in OWNED.items()
                    if table.get(pid, (None, None, None))[1:] == (birth, "R")
                    or (pid in table and table[pid][1] == birth and table[pid][2] not in ("Z", "X"))]
            if not live:
                OWNED.clear()
                return True
            for pid, birth in reversed(live):
                try:
                    if process_snapshot().get(pid, (None, None))[1] == birth:
                        os.kill(pid, sig)
                except ProcessLookupError:
                    pass
            if time.monotonic() >= end:
                break
            time.sleep(0.1)
    table = process_snapshot()
    remaining = [pid for pid, birth in OWNED.items()
                 if pid in table and table[pid][1] == birth and table[pid][2] not in ("Z", "X")]
    if not remaining:
        OWNED.clear()
    return not remaining


def run_bounded(command, cwd, env, logfile, seconds):
    if time.monotonic() >= DEADLINE:
        return {"started": False, "reason": "outer_deadline"}
    started = time.monotonic()
    process = None
    timed_out = False
    with logfile.open("x", encoding="utf-8") as log:
        try:
            process = subprocess.Popen(command, cwd=cwd, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            table = process_snapshot()
            if process.pid not in table:
                process.wait(timeout=5)
            else:
                OWNED[process.pid] = table[process.pid][1]
            while process.poll() is None:
                track_descendants()
                if time.monotonic() >= min(started + seconds, DEADLINE):
                    timed_out = True
                    break
                time.sleep(0.2)
        finally:
            clean = cleanup_owned()
            if process is not None:
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    clean = False
    return {"started": True, "exit_code": None if process is None else process.returncode,
            "timed_out": timed_out, "cleanup_complete": clean,
            "elapsed_seconds": time.monotonic() - started}


def envelope():
    items = []
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file() or p.is_symlink() or p.name in ("OUTPUT_MANIFEST.json", "evidence.zip") or p.name.endswith(".tmp"):
            continue
        raw = p.read_bytes()
        items.append({"path": str(p.relative_to(ROOT)), "bytes": len(raw), "sha256": digest(raw)})
    write_json(ROOT / "OUTPUT_MANIFEST.json", {"schema": "nigeria-pilot-output-v1", "files": items})
    temporary = ROOT / "evidence.zip.tmp"
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
        for item in items:
            archive.write(ROOT / item["path"], item["path"])
        archive.write(ROOT / "OUTPUT_MANIFEST.json", "OUTPUT_MANIFEST.json")
    os.replace(temporary, ROOT / "evidence.zip")


def stop_signal(signum, frame):
    raise InterruptedError("Provider termination signal")


def main():
    ROOT.mkdir(parents=True, exist_ok=False)
    signal.signal(signal.SIGTERM, stop_signal)
    signal.signal(signal.SIGINT, stop_signal)
    write_json(ROOT / "JOB.json", JOB)
    payload = zlib.decompress(base64.b85decode(PAYLOAD_B85))
    if digest(payload) != JOB["payload_sha256"]:
        raise ValueError("Embedded payload hash mismatch")
    files = json.loads(payload)
    if set(files) != set(JOB["sources"]) or set(files) != {"run_baseline.py", "pilot_dev.jsonl", "model_pins.json"}:
        raise ValueError("Embedded source allowlist mismatch")
    source = ROOT / "sources"
    source.mkdir()
    for name, text in files.items():
        raw = text.encode("utf-8")
        if digest(raw) != JOB["sources"][name]:
            raise ValueError("Embedded source hash mismatch")
        (source / name).write_bytes(raw)
    status = {"schema": "nigeria-pilot-execution-v1", "training": False, "status": "RUNNING",
              "models": [], "elapsed_seconds": 0.0}
    write_json(ROOT / "execution.json", status)
    # Scratch caches/dependencies are intentionally outside captured outputs.
    with tempfile.TemporaryDirectory(prefix="nigeria-pilot-") as temporary:
        scratch = Path(temporary)
        deps = scratch / "packages"
        keep = {"PATH", "HOME", "LANG", "LC_ALL", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES",
                "NVIDIA_VISIBLE_DEVICES", "NVIDIA_DRIVER_CAPABILITIES", "CUDA_HOME", "SSL_CERT_FILE",
                "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE"}
        env = {key: value for key, value in os.environ.items() if key in keep}
        env.update(PYTHONPATH=str(deps), PYTHONUNBUFFERED="1", PYTHONNOUSERSITE="1",
                   HF_HOME=str(scratch / "hf"), HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                   HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_PROGRESS_BARS="1",
                   HF_HUB_DOWNLOAD_TIMEOUT="30", HF_HUB_ETAG_TIMEOUT="30",
                   PIP_CONFIG_FILE=os.devnull, PIP_DISABLE_PIP_VERSION_CHECK="1",
                   TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
        import torch
        runtime = {"python": sys.version, "platform": platform.platform(),
                   "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
                   "gpu_count": torch.cuda.device_count(),
                   "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                   "used_device": "cuda:0", "second_allocated_gpu_used": False,
                   "quantization": "NF4", "compute_dtype": "float16",
                   "source_hashes": JOB["sources"], "dependencies_requested": JOB["packages"]}
        write_json(ROOT / "host_environment.json", runtime)
        if runtime["gpu_count"] != 2 or not all("T4" in n for n in runtime["gpus"]):
            raise RuntimeError("Exact two-T4 allocation required; no CPU fallback")
        command = [sys.executable, "-m", "pip", "--isolated", "install", "--no-input",
                   "--no-deps", "--only-binary=:all:", "--index-url", "https://pypi.org/simple",
                   "--target", str(deps), *JOB["packages"]]
        install = run_bounded(command, source, env, ROOT / "dependency_install.log", 300)
        write_json(ROOT / "dependency_install.json", install)
        if install.get("exit_code") != 0 or not install.get("cleanup_complete"):
            raise RuntimeError("Pinned dependency bootstrap failed or timed out")
        installed = {d.metadata["Name"]: d.version for d in importlib.metadata.distributions(path=[str(deps)])}
        write_json(ROOT / "target_package_versions.json", installed)
        for entry in JOB["models"]:
            # Keep the original per-model budget; do not silently shorten a panel.
            if DEADLINE - time.monotonic() < JOB["model_wall_seconds"] + 20:
                status["models"].append({"model": entry["repo_id"], "revision": entry["revision"],
                                         "started": False, "reason": "insufficient_remaining_time"})
                continue
            slug = "qwen3_1_7b" if entry["repo_id"].startswith("Qwen/") else "hypa_llama3_1_8b"
            command = [sys.executable, str(source / "run_baseline.py"),
                       "--model", entry["repo_id"], "--revision", entry["revision"],
                       "--dataset", str(source / "pilot_dev.jsonl"),
                       "--dataset-sha256", JOB["sources"]["pilot_dev.jsonl"],
                       "--output-dir", str(ROOT / slug),
                       "--allow-download", "--device", "cuda:0", "--dtype", "float16",
                       "--quantization", "bnb4", "--max-examples", "48",
                       "--max-input-tokens", "1024", "--max-new-tokens", "8",
                       "--max-total-input-tokens", "49152", "--max-total-new-tokens", "384",
                       "--max-wall-seconds", str(JOB["model_wall_seconds"]),
                       "--max-errors", "3", "--seed", "20261206"]
            result = run_bounded(command, source, env, ROOT / (slug + "_supervisor.log"),
                                 JOB["model_wall_seconds"] + 20)
            result.update(model=entry["repo_id"], revision=entry["revision"])
            status["models"].append(result)
            status["elapsed_seconds"] = time.monotonic() - START
            write_json(ROOT / "execution.json", status)
            envelope()
            if not result.get("cleanup_complete"):
                raise RuntimeError("Owned worker cleanup incomplete; refusing next model")
        status["status"] = "COMPLETE" if len(status["models"]) == 2 and all(
            r.get("started") and r.get("exit_code") == 0 and not r.get("timed_out") and r.get("cleanup_complete")
            for r in status["models"]) else "INCOMPLETE"
        status["elapsed_seconds"] = time.monotonic() - START
        write_json(ROOT / "execution.json", status)
        envelope()
        print(json.dumps(status), flush=True)
        return 0 if status["status"] == "COMPLETE" else 3


if __name__ == "__main__":
    exit_code = 4
    try:
        exit_code = main()
    except BaseException as error:
        clean = cleanup_owned()
        if ROOT.is_dir():
            # No credential variables are forwarded, and provider exceptions are
            # represented by type only; model logs remain in their scoped outputs.
            write_json(ROOT / "host_error.json", {"error_type": type(error).__name__,
                       "cleanup_complete": clean, "elapsed_seconds": time.monotonic() - START})
            envelope()
        print(json.dumps({"status": "FAILED_OR_INTERRUPTED", "error_type": type(error).__name__,
                          "cleanup_complete": clean}), flush=True)
    raise SystemExit(exit_code)

