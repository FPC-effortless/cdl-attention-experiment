"""Immutable, verified train/validation bytes for a pinned WikiText revision.

Development never downloads or materializes the test split.  The encoding
matches COG-MIRAGE-WALSH-001: UTF-8 text and one newline for every source row.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np

DATASET = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-103-raw-v1"
SPLITS = ("train", "validation")
ENCODING = "UTF-8 row + newline; continuous split stream"


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _download_split(revision: str, split: str, shards: list[str], destination: Path) -> dict:
    """Download only the explicitly selected split's pinned parquet shards."""
    if split not in SPLITS:
        raise ValueError("Development loader may access train/validation only")
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as parquet

    digest = hashlib.sha256()
    byte_count = 0
    row_count = 0
    with destination.open("xb") as handle:
        for shard in shards:
            local = hf_hub_download(
                repo_id=DATASET, repo_type="dataset", revision=revision, filename=shard,
            )
            for batch in parquet.ParquetFile(local).iter_batches(batch_size=8192, columns=["text"]):
                for text in batch.column(0).to_pylist():
                    if not isinstance(text, str):
                        raise ValueError(f"Non-text row in {shard}")
                    raw = (text + "\n").encode("utf-8")
                    handle.write(raw)
                    digest.update(raw)
                    byte_count += len(raw)
                    row_count += 1
        handle.flush()
        os.fsync(handle.fileno())
    return {"bytes": byte_count, "sha256": digest.hexdigest(), "rows": row_count, "shards": shards}


def _load_verified(directory: Path, revision: str):
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"Incomplete dataset cache, missing manifest: {directory}")
    meta = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = {
        "dataset": DATASET, "config": DATASET_CONFIG,
        "revision": revision, "encoding": ENCODING,
    }
    if any(meta.get(key) != value for key, value in expected.items()):
        raise ValueError("Dataset cache identity does not match the requested pinned source")
    if set(meta.get("splits", {})) != set(SPLITS):
        raise ValueError("Dataset cache must contain exactly train and validation")
    arrays = {}
    for split in SPLITS:
        path = directory / f"{split}.bin"
        record = meta["splits"][split]
        if not path.is_file() or path.stat().st_size != record["bytes"]:
            raise ValueError(f"Dataset byte length mismatch: {split}")
        if file_sha256(path) != record["sha256"]:
            raise ValueError(f"Dataset SHA-256 mismatch: {split}")
        arrays[split] = np.memmap(path, dtype=np.uint8, mode="r")
    return arrays, meta


def prepare_data(revision: str, cache_dir: str | Path):
    """Return ({train: uint8 array, validation: uint8 array}, manifest).

    A full commit SHA is mandatory.  Existing cache files are verified on every
    call.  New caches become visible only after an atomic directory rename.
    """
    if not isinstance(revision, str) or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError("An exact lowercase 40-character dataset commit SHA is required")
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    directory = cache_dir / f"wikitext-103-raw-v1-{revision}"
    if directory.exists():
        return _load_verified(directory, revision)

    from huggingface_hub import list_repo_files
    files = list_repo_files(repo_id=DATASET, repo_type="dataset", revision=revision)
    shard_map = {
        split: sorted(
            path for path in files
            if path.startswith(f"{DATASET_CONFIG}/{split}-") and path.endswith(".parquet")
        )
        for split in SPLITS
    }
    if any(not paths for paths in shard_map.values()):
        raise ValueError("Pinned WikiText revision is missing train/validation parquet shards")
    staging = Path(tempfile.mkdtemp(prefix=".wikitext-staging-", dir=cache_dir))
    try:
        meta = {
            "schema": "cog-walsh002-data-v1",
            "dataset": DATASET, "config": DATASET_CONFIG,
            "revision": revision, "encoding": ENCODING,
            "evidence_kind": "real_text", "test_accessed": False, "splits": {},
        }
        for split in SPLITS:
            meta["splits"][split] = _download_split(
                revision, split, shard_map[split], staging / f"{split}.bin",
            )
        with (staging / "manifest.json").open("x", encoding="utf-8") as handle:
            json.dump(meta, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.rename(staging, directory)
        except OSError as error:
            # Another process may have atomically installed the same revision.
            if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
        return _load_verified(directory, revision)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
