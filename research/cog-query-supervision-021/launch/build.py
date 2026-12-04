"""Freeze an offline, private two-GPU COG-021 job; never authenticate or submit."""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import random
import zlib

HERE = Path(__file__).resolve().parent
DEFAULT_FILES = (
    "data.py", "models.py", "train.py", "benchmark.py", "PROTOCOL.md",
    "vendor/recovered019.py", "vendor/repair020.py", "vendor/run020.py",
)
DOCKER_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf"
STUDY = {"families": ["cog", "delta", "gru", "attention"],
         "label_fractions": [0.0, 0.05, 1.0], "seeds": [10007, 10009, 10037],
         "steps": 2700, "batch_size": 32, "planned_fit_count": 36,
         "shard_count": 2, "fit_count_per_shard": 18, "matrix_shuffle_seed": 21036}


def matrix_shards():
    jobs = [(family, fraction, seed) for seed in STUDY["seeds"]
            for fraction in STUDY["label_fractions"] for family in STUDY["families"]]
    random.Random(STUDY["matrix_shuffle_seed"]).shuffle(jobs)
    return [[list(job) for job in jobs[index::2]] for index in range(2)]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def source_path(root, name):
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or str(path) != name:
        raise ValueError("Noncanonical source path")
    allowed = name in DEFAULT_FILES or (name.startswith("vendor/") and name.endswith(".py"))
    if not allowed or any(part.startswith(".") for part in path.parts):
        raise ValueError("Source path is outside the explicit source allowlist")
    result = root / name
    if result.is_symlink() or root.resolve() not in result.resolve().parents:
        raise ValueError("Source must be a regular file inside the study")
    if not result.is_file():
        raise FileNotFoundError(name)
    return result


def build(source_root, output, kernel_ref, provider_seconds=5400):
    source_root = source_root.resolve()
    if not re.fullmatch(r"[a-z0-9_-]+/[a-z0-9-]+", kernel_ref):
        raise ValueError("Invalid kernel reference")
    if type(provider_seconds) is not int or not 600 <= provider_seconds <= 5400:
        raise ValueError("Provider cap must be an integer between 600 and 5400 seconds")
    if output.exists():
        raise FileExistsError("Refusing to overwrite a prepared bundle")
    files, hashes = {}, {}
    for name in DEFAULT_FILES:
        raw = source_path(source_root, name).read_bytes()
        if len(raw) > 2_000_000:
            raise ValueError("Source member exceeds bounded payload size")
        files[name] = raw.decode("utf-8")
        hashes[name] = digest(raw)
    payload = json_bytes(files)
    if len(payload) > 4_000_000:
        raise ValueError("Combined source payload too large")
    source_manifest = {"schema": "cog021-source-v1", "files": hashes}
    source_manifest_sha256 = digest(json_bytes(source_manifest))
    kernel_ref = kernel_ref + "-" + source_manifest_sha256[:12]
    job = {
        "schema": "cog021-job-v1", "kernel_ref": kernel_ref,
        "study": STUDY, "provider_seconds": provider_seconds,
        "allocated_gpu_count": 2, "max_allocated_gpu_seconds": 2 * provider_seconds,
        "save_reserve_seconds": 180,
        "calibration_phase_cap_seconds": min(1200, provider_seconds - 300),
        "source_manifest": source_manifest,
        "source_manifest_sha256": source_manifest_sha256,
        "matrix_shards": matrix_shards(),
        "payload_sha256": digest(payload), "docker_image": DOCKER_IMAGE,
    }
    template = (HERE / "run_template.py").read_text()
    marker = "# __COG021_EMBEDDED_PAYLOAD__"
    if template.count(marker) != 1:
        raise ValueError("Worker template marker changed")
    encoded = base64.b85encode(zlib.compress(payload, level=9)).decode("ascii")
    driver = template.replace(marker, "JOB = " + repr(job) + "\nPAYLOAD_B85 = " + repr(encoded))
    compile(driver, "run.py", "exec")
    metadata = {
        "id": kernel_ref, "title": kernel_ref.split("/", 1)[1].replace("-", " "),
        "code_file": "run.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_tpu": False,
        "enable_internet": False, "machine_shape": "NvidiaTeslaT4",
        "docker_image": DOCKER_IMAGE, "docker_image_pinning_type": "original",
        "dataset_sources": [], "kernel_sources": [], "competition_sources": [], "model_sources": [],
    }
    metadata_bytes = json_bytes(metadata)
    receipt = {
        **job, "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_sha256": digest(driver.encode()), "metadata_sha256": digest(metadata_bytes),
        "worker_template_sha256": digest(template.encode()),
        "submitted": False,
        "calibration_policy": "Both actual T4 calibration receipts must pass within this job before either 18-fit shard starts; no shortened fits or CPU fallback.",
    }
    output.mkdir(parents=True)
    (output / "run.py").write_text(driver)
    (output / "kernel-metadata.json").write_bytes(metadata_bytes)
    (output / "SOURCE_MANIFEST.json").write_bytes(json_bytes(source_manifest))
    (output / "BUILD_RECEIPT.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=HERE.parent)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kernel-ref", required=True)
    parser.add_argument("--provider-seconds", type=int, default=5400)
    args = parser.parse_args()
    result = build(args.source_root, args.output, args.kernel_ref, args.provider_seconds)
    print(json.dumps({key: result[key] for key in ("kernel_ref", "run_sha256", "source_manifest_sha256", "provider_seconds", "max_allocated_gpu_seconds", "submitted")}, indent=2))


if __name__ == "__main__":
    main()
