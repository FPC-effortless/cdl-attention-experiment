"""Foreground-only helpers embedded verbatim into the public marimo notebook."""
import base64
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import zipfile
import zlib


class PilotRuntime:
    OUTPUT_NAME = "nigeria_molab_pilot_001"
    PAYLOAD_B85 = "__PUBLIC_INPUT_PAYLOAD__"
    SOURCE_HASHES = {
        "run_baseline.py": "2983f901ef8f02838ac54f77ea50ffeb1f11962d0fc7b3e71963d4f044d2a81d",
        "pilot_dev.jsonl": "60c29ebc5a058d10e1c0aaf27cfdf648993392f73604c51a2cba7c0d10e739fd",
        "model_pins.json": "e3c6541995da588ba8b367a2a54d1bc15939dc407955c38838b95cd26589a39c",
    }
    MODELS = (
        ("qwen3_1_7b", "Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"),
        ("hypa_llama3_1_8b", "hypaai/Hypa-Llama3.1-8b-SFT", "030c33bcd2f181750324395f419b6050f39a7cff"),
    )
    PACKAGES = (
        "transformers==4.57.3", "accelerate==1.12.0", "bitsandbytes==0.48.2",
        "safetensors==0.7.0", "huggingface-hub==0.36.0", "tokenizers==0.22.1",
    )
    KAGGLE_REF = "eweewee2/woyengi-nigeria-pilot-001-20261206-38f6e325e715"
    KAGGLE_ID = 150011758
    KAGGLE_DRIVER = "6ced946d76e30b547a3fb078ee3c421e9e577182cbbd45f3d5ca756a35a83bf8"
    MAX_SECONDS = 1800
    MODEL_SECONDS = 650
    MAX_FILE_BYTES = 16 * 1024 * 1024
    MAX_TOTAL_BYTES = 64 * 1024 * 1024
    ROOT_FILES = {
        "PROTOCOL.json", "ADMISSION.json", "ATTEMPT.json", "execution.json",
        "hardware.json", "dependency_install.json", "dependency_install.log",
        "target_package_versions.json", "host_error.json", "qwen3_1_7b_supervisor.log",
        "hypa_llama3_1_8b_supervisor.log", "sources/run_baseline.py",
        "sources/pilot_dev.jsonl", "sources/model_pins.json",
        "dependency_install.status.json", "qwen3_1_7b_supervisor.status.json",
        "hypa_llama3_1_8b_supervisor.status.json",
    }
    MODEL_FILES = {
        "environment.json", "model_info.json", "run_config.json", "selected_dataset.jsonl",
        "worker.log", "worker_status.json", "progress.json", "predictions.jsonl",
        "choice_predictions.jsonl", "report.json",
    }

    @staticmethod
    def sha(raw):
        return hashlib.sha256(raw).hexdigest()

    @staticmethod
    def utc():
        return datetime.now(timezone.utc).isoformat()

    @classmethod
    def contract(cls):
        return {"schema": "woyengi-nigeria-pilot-molab-v1", "provider": "molab",
                "execution": "interactive_foreground", "training": False,
                "models": [{"slug": s, "repo_id": m, "revision": r} for s, m, r in cls.MODELS],
                "sources": cls.SOURCE_HASHES, "packages": list(cls.PACKAGES),
                "quantization": "NF4", "compute_dtype": "float16", "used_device": "cuda:0",
                "required_visible_gpu_count": 1, "max_combined_experiment_seconds": cls.MAX_SECONDS,
                "max_model_worker_seconds": cls.MODEL_SECONDS, "dependency_install_seconds": 300,
                "finalization_reserve_seconds": 60, "max_examples_per_model": 48,
                "max_input_tokens_per_example": 1024, "max_new_tokens_per_example": 8,
                "max_total_input_tokens_per_model": 49152, "max_total_new_tokens_per_model": 384,
                "seed": 20261206, "private_data": False, "credentials_embedded": False,
                "paid_compute_allowed": False, "single_attempt": True,
                "kaggle_attempt": {"ref": cls.KAGGLE_REF, "kernel_id": cls.KAGGLE_ID,
                                   "version": 1, "driver_sha256": cls.KAGGLE_DRIVER},
                "timing_comparison": "Observed MoLab hardware only; not a T4 timing result",
                "allocation_scope": "Experiment wall limit; not a provider session-shutdown or billing guarantee"}

    @classmethod
    def sources(cls):
        raw = zlib.decompress(base64.b85decode(cls.PAYLOAD_B85))
        if len(raw) > 2_000_000:
            raise ValueError("Embedded input limit exceeded")
        values = json.loads(raw)
        if set(values) != set(cls.SOURCE_HASHES):
            raise ValueError("Unexpected embedded files")
        result = {name: value.encode("utf-8") for name, value in values.items()}
        if any(cls.sha(result[name]) != digest for name, digest in cls.SOURCE_HASHES.items()):
            raise ValueError("Frozen input SHA256 mismatch")
        return result

    @classmethod
    def validate_admission(cls, raw, expected_sha, current_time=None):
        if not isinstance(raw, bytes) or not 0 < len(raw) <= 16384:
            raise ValueError("Upload the compact operator admission receipt")
        if not re.fullmatch(r"[0-9a-f]{64}", expected_sha or "") or cls.sha(raw) != expected_sha:
            raise ValueError("Receipt does not match the separately provided SHA256")
        item = json.loads(raw)
        required = {
            "schema": "woyengi-nigeria-pilot-molab-admission-v1",
            "producer": "root_operator", "kaggle_ref": cls.KAGGLE_REF,
            "kernel_id": cls.KAGGLE_ID, "version": 1, "driver_sha256": cls.KAGGLE_DRIVER,
            "read_only_provider_observation": True, "identity_verified": True,
            "free_molab_gpu_verified": True, "paid_compute_allowed": False,
            "original_outputs_assessed": True, "original_results_usable": False,
            "max_combined_experiment_seconds": cls.MAX_SECONDS,
        }
        allowed_keys = set(required) | {"provider_status", "observed_at_utc", "provider_receipt_sha256",
                                        "fallback_reason", "failure_cause_understood"}
        if set(item) != allowed_keys:
            raise ValueError("Admission receipt fields do not match the public schema")
        if any(item.get(k) != v or type(item.get(k)) is not type(v) for k, v in required.items()):
            raise ValueError("Admission identity or execution contract is not verified")
        if item["provider_status"] not in {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"}:
            raise ValueError("Original Kaggle version 1 must be observed terminal before inference")
        reasons = {"COMPLETE": {"original_incomplete", "original_unusable"},
                   "ERROR": {"original_failed", "original_incomplete", "original_unusable"},
                   "CANCEL_ACKNOWLEDGED": {"confirmed_cancellation"}}
        if item["fallback_reason"] not in reasons[item["provider_status"]]:
            raise ValueError("Fallback reason does not match the terminal original attempt")
        if type(item["failure_cause_understood"]) is not bool or (
                item["provider_status"] != "CANCEL_ACKNOWLEDGED" and item["failure_cause_understood"] is not True):
            raise ValueError("An unexplained original failure does not admit another run")
        if not isinstance(item["provider_receipt_sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", item["provider_receipt_sha256"]):
            raise ValueError("A root provider-observation receipt hash is required")
        if not isinstance(item["observed_at_utc"], str):
            raise ValueError("Admission observation timestamp is missing")
        observed = datetime.fromisoformat(item["observed_at_utc"].replace("Z", "+00:00"))
        if observed.tzinfo is None or observed.utcoffset().total_seconds() != 0:
            raise ValueError("Admission observation must carry a UTC timezone")
        current_time = current_time or datetime.now(timezone.utc)
        age = (current_time - observed).total_seconds()
        if not -60 <= age <= 86400:
            raise ValueError("Admission observation is future-dated or older than 24 hours")
        return item

    @classmethod
    def qualify_gpu(cls):
        result = {"observed_at_utc": cls.utc(), "qualified": False, "provider": "molab",
                  "python": sys.version.split()[0], "machine": platform.machine(),
                  "used_device": "cuda:0", "quantization": "NF4", "compute_dtype": "float16",
                  "training": False, "inference_performed_by_qualification": False,
                  "t4_result": False, "provider_image_digest": None}
        try:
            import torch
            result.update(torch=str(torch.__version__), cuda_runtime=torch.version.cuda,
                          cuda_available=torch.cuda.is_available(), gpu_count=torch.cuda.device_count())
            result["gpus"] = []
            for i in range(result["gpu_count"]):
                p = torch.cuda.get_device_properties(i)
                result["gpus"].append({"index": i, "name": p.name, "total_memory_bytes": p.total_memory,
                                       "compute_capability": [p.major, p.minor]})
            result["torch_cuda_arches"] = torch.cuda.get_arch_list() if result["cuda_available"] else []
            result["qualified"] = (result["cuda_available"] and result["gpu_count"] == 1
                                   and result["gpus"][0]["total_memory_bytes"] >= 15 * 1024**3)
            result["qualification_scope"] = "CUDA discovery and memory only; NF4/model compatibility remains untested"
        except Exception as error:
            result["error_type"] = type(error).__name__
        return result

    @staticmethod
    def write_json(path, value, exclusive=False):
        path.parent.mkdir(parents=True, exist_ok=True)
        if exclusive:
            with path.open("x", encoding="utf-8") as stream:
                json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
        else:
            temporary = path.with_name(path.name + ".tmp")
            with temporary.open("w", encoding="utf-8") as stream:
                json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)

    @classmethod
    def allowed(cls, relative):
        if relative in cls.ROOT_FILES:
            return True
        parts = relative.split("/")
        if parts[0] not in {m[0] for m in cls.MODELS}:
            return False
        return ((len(parts) == 2 and parts[1] in cls.MODEL_FILES)
                or (len(parts) == 3 and parts[1] == "examples"
                    and re.fullmatch(r"[0-9]{6}\.json", parts[2]) is not None
                    and int(parts[2][:6]) < 48))

    @classmethod
    def envelope(cls, root):
        snapshots, total = {}, 0
        for path in sorted(root.rglob("*")):
            name = str(path.relative_to(root))
            if not path.is_file() or path.is_symlink() or not cls.allowed(name):
                continue
            if path.stat().st_size > cls.MAX_FILE_BYTES:
                raise ValueError("Scoped evidence file exceeds size bound")
            raw = path.read_bytes()
            total += len(raw)
            if len(raw) > cls.MAX_FILE_BYTES or total > cls.MAX_TOTAL_BYTES:
                raise ValueError("Scoped evidence exceeds byte bound")
            snapshots[name] = raw
        manifest = {"schema": "nigeria-molab-output-v1", "created_at_utc": cls.utc(),
                    "snapshot_scope": "Allowed files as read; may include incomplete model work",
                    "files": [{"path": k, "bytes": len(v), "sha256": cls.sha(v)} for k, v in snapshots.items()]}
        cls.write_json(root / "OUTPUT_MANIFEST.json", manifest)
        temporary = root / "evidence.zip.tmp"
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
            for name, raw in snapshots.items():
                archive.writestr(name, raw)
            archive.writestr("OUTPUT_MANIFEST.json", json.dumps(manifest, indent=2) + "\n")
        os.replace(temporary, root / "evidence.zip")
        return root / "evidence.zip"

    @staticmethod
    def proc_identity(pid):
        try:
            values = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
            return {"state": values[0], "parent": int(values[1]), "start": values[19]}
        except (OSError, ValueError, IndexError):
            return None

    @classmethod
    def track_descendants(cls, root_pid, known):
        root_identity = cls.proc_identity(root_pid)
        if root_identity is None or (root_pid in known and known[root_pid] != root_identity["start"]):
            return
        table = {}
        for path in Path("/proc").iterdir():
            if path.name.isdigit():
                pid = int(path.name)
                value = cls.proc_identity(pid)
                if value is not None:
                    table[pid] = value
        selected, changed = {root_pid}, True
        while changed:
            changed = False
            for pid, item in table.items():
                if item["parent"] in selected and pid not in selected:
                    selected.add(pid)
                    changed = True
        for pid in selected:
            if pid in table:
                known[pid] = table[pid]["start"]

    @classmethod
    def cleanup(cls, process, known):
        cls.track_descendants(process.pid, known)
        for signum in (signal.SIGTERM, signal.SIGKILL):
            for pid, start in sorted(known.items(), reverse=True):
                actual = cls.proc_identity(pid)
                if actual and actual["start"] == start and actual["state"] not in {"Z", "X"}:
                    try:
                        os.kill(pid, signum)
                    except ProcessLookupError:
                        pass
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                pass
            time.sleep(0.1)
        return all((actual := cls.proc_identity(pid)) is None or actual["start"] != start
                   or actual["state"] in {"Z", "X"} for pid, start in known.items())

    @classmethod
    def foreground(cls, command, env, log_path, seconds, deadline, tick):
        started, last_tick, known = time.monotonic(), 0.0, {}
        timed_out, interrupted, process, clean = False, False, None, True
        try:
            with log_path.open("x", encoding="utf-8") as stream:
                process = subprocess.Popen(command, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                           start_new_session=False)
                cls.track_descendants(process.pid, known)
                while process.poll() is None:
                    cls.track_descendants(process.pid, known)
                    if time.monotonic() - started >= seconds or time.monotonic() >= deadline - 60:
                        timed_out = True
                        break
                    if time.monotonic() - last_tick >= 10:
                        tick()
                        last_tick = time.monotonic()
                    time.sleep(0.5)
        except BaseException:
            interrupted = True
            raise
        finally:
            if process is not None:
                clean = cls.cleanup(process, known)
            cls.write_json(log_path.with_suffix(".status.json"), {"exit_code": None if process is None else process.returncode,
                "timed_out": timed_out, "interrupted": interrupted, "cleanup_complete": clean,
                "elapsed_seconds": time.monotonic() - started})
        return {"exit_code": process.returncode, "timed_out": timed_out, "cleanup_complete": clean,
                "elapsed_seconds": time.monotonic() - started}

    @classmethod
    def model_command(cls, source, output, model, revision):
        return [sys.executable, str(source / "run_baseline.py"), "--model", model, "--revision", revision,
                "--dataset", str(source / "pilot_dev.jsonl"), "--dataset-sha256", cls.SOURCE_HASHES["pilot_dev.jsonl"],
                "--output-dir", str(output), "--allow-download", "--device", "cuda:0", "--dtype", "float16",
                "--quantization", "bnb4", "--max-examples", "48", "--max-input-tokens", "1024",
                "--max-new-tokens", "8", "--max-total-input-tokens", "49152", "--max-total-new-tokens", "384",
                "--max-wall-seconds", str(cls.MODEL_SECONDS), "--max-errors", "3", "--seed", "20261206"]

    @classmethod
    def summary(cls, root):
        rows = []
        for slug, model, revision in cls.MODELS:
            folder = root / slug
            row = {"model": model, "revision": revision[:12], "completed_examples": 0,
                   "status": "not started", "measurement": "MoLab GPU / NF4 / FP16"}
            try:
                if (folder / "progress.json").is_file():
                    progress = json.loads((folder / "progress.json").read_text())
                    row.update(completed_examples=progress.get("completed_examples", 0), status="in progress")
                if (folder / "worker_status.json").is_file():
                    row["status"] = json.loads((folder / "worker_status.json").read_text()).get("status")
                if (folder / "report.json").is_file():
                    report = json.loads((folder / "report.json").read_text())
                    row["report_available"] = True
                    row["complete_selected_panel"] = report.get("complete_selected_panel", False)
            except (OSError, ValueError):
                row["status"] = "checkpoint being written"
            rows.append(row)
        return rows

    @classmethod
    def results(cls, root):
        rows = []
        for slug, model, revision in cls.MODELS:
            path = root / slug / "report.json"
            if path.is_file():
                report = json.loads(path.read_text())
                for language, metrics in report.get("by_language", {}).items():
                    rows.append({"model": model, "language": language, **metrics})
        return rows

    @classmethod
    def output_root(cls):
        return Path.cwd() / cls.OUTPUT_NAME

    @classmethod
    def execute(cls, receipt_raw, expected_sha, root, tick):
        admission = cls.validate_admission(receipt_raw, expected_sha)
        source_bytes = cls.sources()
        hardware = cls.qualify_gpu()
        if not hardware["qualified"]:
            raise ValueError("Exactly one CUDA GPU with at least 15 GiB must qualify; no CPU fallback")
        root.mkdir(mode=0o700, exist_ok=False)
        started, deadline = time.monotonic(), time.monotonic() + cls.MAX_SECONDS
        state = {"schema": "nigeria-molab-execution-v1", "status": "RUNNING", "training": False,
                 "started_at_utc": cls.utc(), "models": [], "elapsed_seconds": 0.0}
        cls.write_json(root / "ATTEMPT.json", {"created_at_utc": cls.utc(), "single_attempt": True,
                       "admission_sha256": expected_sha, "sources": cls.SOURCE_HASHES}, exclusive=True)
        cls.write_json(root / "PROTOCOL.json", cls.contract(), exclusive=True)
        cls.write_json(root / "ADMISSION.json", admission, exclusive=True)
        cls.write_json(root / "hardware.json", hardware, exclusive=True)
        cls.write_json(root / "execution.json", state)
        source = root / "sources"
        source.mkdir()
        for name, raw in source_bytes.items():
            (source / name).write_bytes(raw)
        try:
            with tempfile.TemporaryDirectory(prefix="nigeria-molab-cache-") as temporary:
                scratch = Path(temporary)
                deps = scratch / "packages"
                keep = {"PATH", "HOME", "LANG", "LC_ALL", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES",
                        "NVIDIA_VISIBLE_DEVICES", "NVIDIA_DRIVER_CAPABILITIES", "CUDA_HOME",
                        "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE"}
                env = {k: v for k, v in os.environ.items() if k in keep}
                env.update(PYTHONPATH=str(deps), PYTHONUNBUFFERED="1", PYTHONNOUSERSITE="1",
                           HF_HOME=str(scratch / "hf"), HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                           HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_PROGRESS_BARS="1",
                           HF_HUB_DOWNLOAD_TIMEOUT="30", HF_HUB_ETAG_TIMEOUT="30",
                           TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
                           PIP_CONFIG_FILE=os.devnull, PIP_DISABLE_PIP_VERSION_CHECK="1")
                if importlib.util.find_spec("pip") is not None:
                    install = [sys.executable, "-m", "pip", "--isolated", "install", "--no-input",
                               "--no-deps", "--only-binary=:all:", "--index-url", "https://pypi.org/simple",
                               "--target", str(deps), *cls.PACKAGES]
                elif shutil.which("uv"):
                    install = [shutil.which("uv"), "--no-config", "pip", "install", "--python", sys.executable,
                               "--no-deps", "--only-binary", ":all:", "--index-url", "https://pypi.org/simple",
                               "--target", str(deps), *cls.PACKAGES]
                else:
                    raise RuntimeError("No supported wheel installer; image Torch will not be replaced")

                def checkpoint(stage):
                    state["stage"] = stage
                    state["elapsed_seconds"] = time.monotonic() - started
                    cls.write_json(root / "execution.json", state)
                    archive = cls.envelope(root)
                    tick(stage, cls.summary(root), archive)

                bootstrap = cls.foreground(install, env, root / "dependency_install.log", 300, deadline,
                                           lambda: checkpoint("Installing exact inference dependencies"))
                cls.write_json(root / "dependency_install.json", bootstrap)
                if bootstrap["exit_code"] != 0 or bootstrap["timed_out"] or not bootstrap["cleanup_complete"]:
                    raise RuntimeError("Pinned dependency bootstrap failed or timed out")
                versions = {re.sub(r"[-_.]+", "-", d.metadata["Name"].lower()): d.version
                            for d in importlib.metadata.distributions(path=[str(deps)])}
                cls.write_json(root / "target_package_versions.json", versions)
                if any(versions.get(p.split("==")[0]) != p.split("==")[1] for p in cls.PACKAGES):
                    raise RuntimeError("Installed dependency versions differ from the pins")
                for slug, model, revision in cls.MODELS:
                    cls.validate_admission(receipt_raw, expected_sha)
                    if deadline - time.monotonic() < cls.MODEL_SECONDS + 80:
                        state["models"].append({"model": model, "revision": revision, "started": False,
                                                "reason": "insufficient_remaining_experiment_time"})
                        continue
                    command = cls.model_command(source, root / slug, model, revision)
                    result = cls.foreground(command, env, root / (slug + "_supervisor.log"), cls.MODEL_SECONDS,
                                            deadline, lambda: checkpoint("Running " + model))
                    result.update(model=model, revision=revision, started=True)
                    state["models"].append(result)
                    checkpoint("Finished " + model)
                    if not result["cleanup_complete"]:
                        raise RuntimeError("Owned process cleanup failed; next model is refused")
                state["status"] = "COMPLETE" if len(state["models"]) == 2 and all(
                    m.get("started") and m.get("exit_code") == 0 and not m.get("timed_out")
                    and m.get("cleanup_complete") for m in state["models"]) else "INCOMPLETE"
        except BaseException as error:
            state["status"] = "FAILED_OR_INTERRUPTED"
            cls.write_json(root / "host_error.json", {"error_type": type(error).__name__,
                           "elapsed_seconds": time.monotonic() - started})
        finally:
            state["elapsed_seconds"] = time.monotonic() - started
            state["finished_at_utc"] = cls.utc()
            cls.write_json(root / "execution.json", state)
            archive = cls.envelope(root)
            tick(state["status"], cls.summary(root), archive)
        return state
