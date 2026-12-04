#!/usr/bin/env python3
"""Read an immutable GitHub revision and verify the complete COG-021 archive.

This tool only downloads public evidence. It never contacts the training
provider, trains a model, writes GitHub, or extracts the archive. The original
archive manifest is preserved; remote verification gets a separate receipt.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import zipfile


REPOSITORY = "FPC-effortless/cdl-attention-experiment"
PART_DIRECTORY = "research/cog-query-supervision-021/evidence/checkpoint-parts"
EXPECTED_MANIFEST_SHA256 = (
    "fb2658a614eb7e6f86a778f417f1d239ca2c82f326e8385178b5af3cc2719fe5"
)
EXPECTED_ARCHIVE_SHA256 = (
    "ad322ec2abc9d01f08f5a1153456684406bfaf622d659b93e12beb02f53396d1"
)
EXPECTED_ARCHIVE_BYTES = 27_503_006
EXPECTED_MEMBER_COUNT = 214
EXPECTED_PART_COUNT = 27


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def safe_name(value: str, *, flat: bool = False) -> str:
    name = PurePosixPath(value)
    if (
        not value
        or name.is_absolute()
        or ".." in name.parts
        or "\\" in value
        or str(name) != value
        or (flat and len(name.parts) != 1)
    ):
        raise ValueError("Manifest contains an unsafe or noncanonical name")
    return value


def validate_bytes(data: bytes, expected: dict, *, git_blob: bool = False) -> None:
    if len(data) != expected["bytes"]:
        raise ValueError(f"Byte count mismatch for {expected['name']}")
    if sha256(data) != expected["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {expected['name']}")
    if git_blob:
        header = f"blob {len(data)}\0".encode("ascii")
        actual = hashlib.sha1(header + data).hexdigest()
        if actual != expected["git_blob_sha1"]:
            raise ValueError(f"Git blob identity mismatch for {expected['name']}")


def fetch_exact(url: str, size: int, *, attempts: int = 3) -> tuple[bytes, int]:
    """Bound response size, attempts, timeouts, and redirects; never log headers."""
    for attempt in range(1, attempts + 1):
        try:
            request = Request(url, headers={"User-Agent": "cog021-custody-verifier/1"})
            with urlopen(request, timeout=40) as response:
                if response.geturl() != url:
                    raise ValueError("Unexpected redirect while reading evidence")
                data = response.read(size + 1)
            if len(data) != size:
                raise ValueError("Remote response has an unexpected byte count")
            return data, attempt
        except (HTTPError, URLError, TimeoutError, ConnectionError):
            if attempt == attempts:
                raise
            time.sleep(attempt)
    raise AssertionError("Unreachable retry state")


def atomic_write(path: Path, data: bytes) -> None:
    temporary = path.with_name(path.name + ".partial")
    temporary.write_bytes(data)
    temporary.replace(path)


def verify_zip(path: Path, manifest: dict) -> None:
    expected = {member["name"]: member for member in manifest["members"]}
    if len(expected) != len(manifest["members"]):
        raise ValueError("Duplicate expected archive members")
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or set(names) != set(expected):
            raise ValueError("Archive member coverage mismatch")
        if len(names) != EXPECTED_MEMBER_COUNT:
            raise ValueError("Unexpected archive member count")
        corrupt = archive.testzip()
        if corrupt is not None:
            raise ValueError(f"ZIP CRC failure for {corrupt}")
        for name in names:
            safe_name(name)
            validate_bytes(archive.read(name), expected[name])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("commit", help="Full immutable 40-character Git commit SHA")
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "evidence/checkpoint-parts/MANIFEST.json",
    )
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.commit):
        parser.error("commit must be a full lowercase 40-character Git SHA")
    local_manifest_bytes = args.manifest.read_bytes()
    if sha256(local_manifest_bytes) != EXPECTED_MANIFEST_SHA256:
        raise ValueError("Local manifest does not match the frozen archive manifest")
    manifest = json.loads(local_manifest_bytes)
    archive_identity = manifest["archive"]
    if (
        archive_identity["sha256"] != EXPECTED_ARCHIVE_SHA256
        or archive_identity["bytes"] != EXPECTED_ARCHIVE_BYTES
        or archive_identity["member_count"] != EXPECTED_MEMBER_COUNT
        or len(manifest["parts"]) != EXPECTED_PART_COUNT
    ):
        raise ValueError("Manifest archive identity mismatch")
    safe_name(archive_identity["name"], flat=True)
    part_names = [safe_name(part["name"], flat=True) for part in manifest["parts"]]
    if len(set(part_names)) != EXPECTED_PART_COUNT:
        raise ValueError("Duplicate archive parts")
    if sum(part["bytes"] for part in manifest["parts"]) != EXPECTED_ARCHIVE_BYTES:
        raise ValueError("Part byte counts do not sum to the archive size")

    # Keep verification outputs away from the immutable envelope and repository
    # evidence sources. The selected output directory must be new or empty.
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("output_dir must be new or empty")
    output.mkdir(parents=True, exist_ok=True)
    base = f"https://raw.githubusercontent.com/{REPOSITORY}/{args.commit}/{PART_DIRECTORY}"
    manifest_url = f"{base}/MANIFEST.json"
    remote_manifest_bytes, manifest_attempts = fetch_exact(
        manifest_url, len(local_manifest_bytes)
    )
    if remote_manifest_bytes != local_manifest_bytes:
        raise ValueError("Remote manifest differs from the pinned local manifest")
    atomic_write(output / "MANIFEST.json", remote_manifest_bytes)
    started = datetime.now(timezone.utc).isoformat()
    start_clock = time.monotonic()

    def download_part(part: dict) -> dict:
        url = f"{base}/{part['name']}"
        data, attempts = fetch_exact(url, part["bytes"])
        validate_bytes(data, part, git_blob=True)
        atomic_write(output / part["name"], data)
        return dict(part, url=url, download_attempts=attempts, verified=True)

    downloaded = {}
    with ThreadPoolExecutor(max_workers=6) as executor:
        futures = {executor.submit(download_part, part): part for part in manifest["parts"]}
        for future in as_completed(futures):
            result = future.result()
            downloaded[result["name"]] = result
            print(f"Verified remote archive parts: {len(downloaded)}/{EXPECTED_PART_COUNT}", flush=True)

    archive_path = output / archive_identity["name"]
    temporary_archive = archive_path.with_name(archive_path.name + ".partial")
    digest = hashlib.sha256()
    total = 0
    with temporary_archive.open("wb") as destination:
        for part in manifest["parts"]:
            data = (output / part["name"]).read_bytes()
            validate_bytes(data, part, git_blob=True)
            destination.write(data)
            digest.update(data)
            total += len(data)
    if total != EXPECTED_ARCHIVE_BYTES or digest.hexdigest() != EXPECTED_ARCHIVE_SHA256:
        raise ValueError("Reconstructed remote archive identity mismatch")
    verify_zip(temporary_archive, manifest)
    temporary_archive.replace(archive_path)
    receipt = {
        "schema": "cog021-remote-custody-verification-v1",
        "study": "COG-QUERY-SUPERVISION-021",
        "repository": REPOSITORY,
        "commit": args.commit,
        "started_utc": started,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.monotonic() - start_clock,
        "method": "Unauthenticated public HTTPS readback at an immutable Git commit",
        "remote_custody_verified": True,
        "manifest": {
            "url": manifest_url,
            "sha256": EXPECTED_MANIFEST_SHA256,
            "bytes": len(local_manifest_bytes),
            "download_attempts": manifest_attempts,
            "exact_match_to_pinned_local_manifest": True,
        },
        "archive": dict(archive_identity),
        "parts": [downloaded[name] for name in part_names],
        "checks": {
            "parts_count": EXPECTED_PART_COUNT,
            "all_part_byte_counts_and_sha256_match": True,
            "all_part_git_blob_sha1_match": True,
            "reassembled_archive_byte_count_and_sha256_match": True,
            "zip_crc_passed": True,
            "archive_member_coverage_exact": True,
            "all_214_member_byte_counts_and_sha256_match": True,
        },
        "scientific_acceptance": "NOT_DETERMINED_BY_CUSTODY_TOOL",
        "training_or_provider_mutations": 0,
    }
    atomic_write(
        output / "REMOTE_CUSTODY.json",
        (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )
    print(json.dumps({
        "remote_custody_verified": True,
        "commit": args.commit,
        "archive_sha256": EXPECTED_ARCHIVE_SHA256,
        "parts": EXPECTED_PART_COUNT,
        "members": EXPECTED_MEMBER_COUNT,
    }), flush=True)


if __name__ == "__main__":
    main()
