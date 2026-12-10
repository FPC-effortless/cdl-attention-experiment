"""Admit only authenticated historical development evidence."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "sources/cog-surrogate-001"
WALSH_SHA256 = "aad46aa9a1c6fba06e74f7b4e560c9b9e496a0def4fa44bab1263fed7c920699"
NORMALIZED_SHA256 = "38772acb94cc853eb592e1ecd40d4bd0ecc8d8aef8691af93861a784028d747a"
VALIDATOR_SHA256 = "9dff47f989da9e1291f2e8785913de90789e885aab048325ff125d1f63f9fff8"


def checked_bytes(path: Path, expected: str) -> bytes:
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Source digest mismatch: {Path(path).name}")
    return raw


def verify_sources() -> list[dict]:
    manifest = json.loads((ROOT / "SOURCE_MANIFEST.json").read_text())
    result = []
    for entry in manifest["files"]:
        path = ROOT / entry["path"]
        if not path.resolve().is_relative_to((ROOT / "sources").resolve()):
            raise ValueError("Manifest source escaped source directory")
        raw = checked_bytes(path, entry["sha256"])
        blob_sha = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
        if blob_sha != entry["git_blob_sha1"]:
            raise ValueError("Git blob digest mismatch")
        result.append({"path": entry["path"], "sha256": entry["sha256"],
                       "size_bytes": len(raw), "verified": True})
    return result


def validate_walsh(data: dict) -> dict:
    # Reuse the independently reviewed, pinned scientific validator. Compile the
    # checked buffer, rather than reopening the path after authentication.
    path = SOURCE / "continuation.py"
    raw = checked_bytes(path, VALIDATOR_SHA256)
    namespace = {"__name__": "pinned_continuation_validator", "__file__": str(path)}
    exec(compile(raw, str(path), "exec"), namespace)
    lookup = namespace["validate_payload"](data)
    if data.get("execution_identity", {}).get("data", {}).get("test_accessed") is not False:
        raise ValueError("Missing or protected panel data role")
    return lookup


def load_walsh(path: Path | None = None) -> tuple[dict, dict]:
    path = path or SOURCE / "sources/walsh002/gpu_equal_time.json"
    data = json.loads(checked_bytes(path, WALSH_SHA256))
    return data, validate_walsh(data)


def normalized_path() -> Path:
    path = SOURCE / "evidence/normalized.json"
    checked_bytes(path, NORMALIZED_SHA256)
    return path
