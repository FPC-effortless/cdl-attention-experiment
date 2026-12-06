"""Build a new private, online, inference-only Nigeria Challenge Kaggle bundle."""
from __future__ import annotations
import argparse
import ast
import base64
import hashlib
import json
from pathlib import Path
import re
import zlib

HERE = Path(__file__).resolve().parent
FILES = ("run_baseline.py", "pilot_dev.jsonl", "model_pins.json")
IMAGE = "gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf"
MODEL_PINS = {
    "Qwen/Qwen3-1.7B": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
    "hypaai/Hypa-Llama3.1-8b-SFT": "030c33bcd2f181750324395f419b6050f39a7cff",
}
DEFAULT_PACKAGES = (
    "transformers==4.57.3", "accelerate==1.12.0", "bitsandbytes==0.48.2",
    "safetensors==0.7.0", "huggingface-hub==0.36.0", "tokenizers==0.22.1",
)
PACKAGE_NAMES = {"transformers", "accelerate", "bitsandbytes", "safetensors", "huggingface-hub",
                 "tokenizers", "packaging", "filelock", "regex", "pyyaml", "requests", "tqdm",
                 "fsspec", "numpy", "hf-xet"}


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def package_pins(packages):
    found = {}
    for item in packages:
        match = re.fullmatch(r"([a-z0-9-]+)==([0-9]+(?:\.[0-9]+){1,3})", item)
        if not match or match.group(1) not in PACKAGE_NAMES or match.group(1) in found:
            raise ValueError("Dependencies must be unique allowlisted names with exact stable versions")
        found[match.group(1)] = item
    if not {"transformers", "accelerate", "bitsandbytes", "safetensors", "huggingface-hub"} <= set(found):
        raise ValueError("Missing required pinned inference dependencies")
    return sorted(found.values())


def read_sources(root):
    result = {}
    for name in FILES:
        path = root / name
        if path.is_symlink() or not path.is_file() or path.resolve().parent != root.resolve():
            raise ValueError("Source must be an ordinary allowlisted file in the study directory")
        raw = path.read_bytes()
        if len(raw) > 2_000_000:
            raise ValueError("Source payload is oversized")
        result[name] = raw.decode("utf-8")
    compile(result["run_baseline.py"], "run_baseline.py", "exec")
    pins = json.loads(result["model_pins.json"])
    if not isinstance(pins, list) or len(pins) != 2 or {
        p.get("repo_id"): p.get("revision") for p in pins
    } != MODEL_PINS or any(p.get("gated") is not False or p.get("access_checked") is not True for p in pins):
        raise ValueError("The two approved public immutable model pins are required")
    rows = [json.loads(line) for line in result["pilot_dev.jsonl"].splitlines()]
    if len(rows) != 48 or len({r.get("id") for r in rows}) != 48:
        raise ValueError("This pilot requires exactly 48 distinct development examples")
    if any(r.get("reference") not in ("A", "B", "C", "D") for r in rows):
        raise ValueError("Invalid fixed-choice reference")
    return result


def build(source_root, output, kernel_base, packages):
    if not re.fullmatch(r"eweewee2/[a-z0-9][a-z0-9-]{5,60}", kernel_base):
        raise ValueError("Expected a new eweewee2 kernel base name")
    if output.exists():
        raise FileExistsError("Refusing to overwrite an existing bundle")
    files = read_sources(source_root)
    payload = canonical(files)
    hashes = {name: sha(text.encode("utf-8")) for name, text in files.items()}
    deps = package_pins(packages)
    identity = sha(canonical({"sources": hashes, "packages": deps, "models": MODEL_PINS}))
    kernel_ref = kernel_base + "-" + identity[:12]
    job = {
        "schema": "woyengi-nigeria-pilot-kaggle-v1",
        "kernel_ref": kernel_ref, "provider_seconds": 1800, "allocated_gpu_count": 2,
        "max_allocated_gpu_seconds": 3600, "save_reserve_seconds": 120,
        "model_wall_seconds": 650, "training": False, "inference_only": True,
        "used_device": "cuda:0", "sequential_models": True,
        "internet": True, "is_private": True, "pay_to_scale_permitted": False,
        "sources": hashes, "payload_sha256": sha(payload), "packages": deps,
        "models": [{"repo_id": key, "revision": revision} for key, revision in MODEL_PINS.items()],
        "docker_image": IMAGE, "identity_sha256": identity,
    }
    template = (HERE / "kaggle_template.py").read_text()
    marker = "# __NIGERIA_PILOT_PAYLOAD__"
    if template.count(marker) != 1:
        raise ValueError("Template marker is not unique")
    encoded = base64.b85encode(zlib.compress(payload, level=9)).decode("ascii")
    driver = template.replace(marker, "JOB = " + repr(job) + "\nPAYLOAD_B85 = " + repr(encoded))
    compile(driver, "run.py", "exec")
    metadata = {
        "id": kernel_ref, "title": kernel_ref.split("/", 1)[1].replace("-", " "),
        "code_file": "run.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4", "docker_image": IMAGE, "docker_image_pinning_type": "original",
        "dataset_sources": [], "kernel_sources": [], "competition_sources": [], "model_sources": [],
    }
    output.mkdir(parents=True)
    (output / "run.py").write_bytes(driver.encode("utf-8"))
    (output / "kernel-metadata.json").write_bytes(canonical(metadata))
    receipt = {"schema": "woyengi-nigeria-pilot-build-v1", "job": job,
               "run_sha256": sha(driver.encode("utf-8")), "metadata_sha256": sha(canonical(metadata)),
               "template_sha256": sha(template.encode("utf-8")), "submitted": False}
    (output / "BUILD_RECEIPT.json").write_bytes(canonical(receipt))
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=HERE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kernel-base", required=True)
    parser.add_argument("--package", action="append", help="Exact official NAME==VERSION; replaces defaults if supplied")
    args = parser.parse_args()
    receipt = build(args.source_root.resolve(), args.output, args.kernel_base, args.package or DEFAULT_PACKAGES)
    print(json.dumps({"submitted": False, "kernel_ref": receipt["job"]["kernel_ref"],
                      "run_sha256": receipt["run_sha256"], "sources": receipt["job"]["sources"],
                      "packages": receipt["job"]["packages"], "max_allocated_gpu_seconds": 3600}, indent=2))


if __name__ == "__main__":
    main()

