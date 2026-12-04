"""Verify and package an exact downloaded COG-021 worker envelope locally.

No provider access, model execution, publication, or scientific acceptance occurs.
Partial/negative worker outcomes are preserved when their envelope verifies.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import stat
import zipfile

PART_BYTES = 1 << 20
WORKER_PREFIX = "cog_query_supervision_021"
ARCHIVE_NAME = "COG_QUERY_SUPERVISION_021_evidence.zip"
ENVELOPE_NAME = "EVIDENCE_SHA256.json"
FIXED_TIME = (1980, 1, 1, 0, 0, 0)


class CustodyError(ValueError):
    """The supplied local evidence does not satisfy its custody contract."""


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical_json(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def strict_json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise CustodyError("Duplicate JSON object key")
            result[key] = value
        return result

    def bad_constant(value):
        raise CustodyError("Nonfinite JSON constant")

    return json.loads(raw, object_pairs_hook=pairs, parse_constant=bad_constant)


def checked_digest(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise CustodyError("Invalid SHA-256 digest")
    return value


def relative_name(value):
    if not isinstance(value, str) or not value or any(c in value for c in ("\\", "\x00", ":")):
        raise CustodyError("Unsafe evidence member name")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or str(path) != value:
        raise CustodyError("Noncanonical evidence member path")
    if any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise CustodyError("Control character in evidence member name")
    return value


def regular_bytes(path):
    if path.is_symlink() or not stat.S_ISREG(path.stat().st_mode):
        raise CustodyError("Evidence must be a regular file, never a symlink")
    return path.read_bytes()


def verify_envelope(workdir):
    """Return original bytes/hashes; require all actual files to be accounted for."""
    if workdir.is_symlink() or not workdir.is_dir():
        raise CustodyError("Worker root must be an existing nonsymlink directory")
    actual = {}
    for path in sorted(workdir.rglob("*")):
        if path.is_symlink():
            raise CustodyError("Symlink in worker evidence")
        if path.is_dir():
            continue
        if not stat.S_ISREG(path.stat().st_mode):
            raise CustodyError("Nonregular object in worker evidence")
        name = relative_name(path.relative_to(workdir).as_posix())
        actual[name] = path
    if ENVELOPE_NAME not in actual:
        raise CustodyError("Worker EVIDENCE_SHA256.json is missing")
    envelope_raw = regular_bytes(actual[ENVELOPE_NAME])
    hashes = strict_json(envelope_raw)
    if not isinstance(hashes, dict) or ENVELOPE_NAME in hashes:
        raise CustodyError("Invalid or self-referencing worker envelope")
    for name, digest in hashes.items():
        relative_name(name)
        checked_digest(digest)
    if set(actual) != set(hashes) | {ENVELOPE_NAME}:
        raise CustodyError("Worker envelope has missing or unlisted evidence files")
    verified = {}
    for name in sorted(actual):
        raw = regular_bytes(actual[name])
        if name == ENVELOPE_NAME:
            if raw != envelope_raw:
                raise CustodyError("Worker envelope changed during verification")
        elif sha256(raw) != hashes[name]:
            raise CustodyError("Worker member does not match its recorded SHA-256")
        verified[name] = {"path": actual[name], "bytes": len(raw), "sha256": sha256(raw)}
    return verified


def verify_identity(workdir, verified, build_path, reconciliation_path, driver_path):
    """Bind the local envelope to supplied, already reconciled provider identity."""
    build_raw = regular_bytes(build_path)
    reconciliation_raw = regular_bytes(reconciliation_path)
    driver_raw = regular_bytes(driver_path)
    build, reconciliation = strict_json(build_raw), strict_json(reconciliation_raw)
    if not isinstance(build, dict) or not isinstance(reconciliation, dict):
        raise CustodyError("Identity receipts must be JSON objects")
    kernel_ref = build.get("kernel_ref")
    if (not isinstance(kernel_ref, str)
            or re.fullmatch(r"[a-z0-9_-]+/[a-z0-9-]+", kernel_ref) is None):
        raise CustodyError("Invalid canonical provider reference")
    driver_sha = checked_digest(build.get("run_sha256"))
    source_sha = checked_digest(build.get("source_manifest_sha256"))
    checked_digest(build.get("payload_sha256"))
    source_manifest = build.get("source_manifest")
    if sha256(canonical_json(source_manifest)) != source_sha:
        raise CustodyError("Build source manifest digest mismatch")
    if (sha256(driver_raw) != driver_sha or reconciliation.get("run_sha256") != driver_sha
            or reconciliation.get("canonical_ref") != build.get("kernel_ref")
            or reconciliation.get("exact_provider_source_verified") is not True
            or type(reconciliation.get("kernel_id")) is not int or reconciliation["kernel_id"] <= 0
            or type(reconciliation.get("version")) is not int or reconciliation["version"] != 1):
        raise CustodyError("Provider driver/reconciliation identity mismatch")
    execution_name = "evidence/execution.json"
    if execution_name not in verified:
        raise CustodyError("Worker execution receipt is missing")
    execution = strict_json(regular_bytes(workdir / execution_name))
    job = execution.get("job", {}) if isinstance(execution, dict) else {}
    for field in ("kernel_ref", "source_manifest", "source_manifest_sha256", "payload_sha256"):
        if job.get(field) != build.get(field):
            raise CustodyError("Worker job identity disagrees with the frozen build")
    expected_sources = source_manifest.get("files", {}) if isinstance(source_manifest, dict) else {}
    if not expected_sources:
        raise CustodyError("Frozen source manifest contains no members")
    present, missing = [], []
    for name, digest in sorted(expected_sources.items()):
        relative_name(name)
        checked_digest(digest)
        member = "source/" + name
        if member not in verified:
            missing.append(name)
        elif verified[member]["sha256"] != digest:
            raise CustodyError("Present worker source differs from the frozen source")
        else:
            present.append(name)
    identity = {
        "study": "COG-QUERY-SUPERVISION-021", "kernel_ref": build["kernel_ref"],
        "kernel_id": reconciliation["kernel_id"], "version": reconciliation["version"],
        "run_sha256": driver_sha, "source_manifest_sha256": source_sha,
        "worker_status": execution.get("status"),
        "worker_training_started": execution.get("training_started"),
        "present_frozen_source_members": present, "missing_frozen_source_members": missing,
        "provider_source_verification_basis": "supplied read-only reconciliation plus exact local driver bytes",
    }
    provenance = {
        "provenance/BUILD_RECEIPT.json": build_raw,
        "provenance/RECONCILED_LAUNCH.json": reconciliation_raw,
        "provenance/run.py": driver_raw,
        "provenance/archive_results.py": regular_bytes(Path(__file__).resolve()),
    }
    return identity, provenance


def zip_info(name, size):
    info = zipfile.ZipInfo(name, FIXED_TIME)
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    info.compress_type = zipfile.ZIP_STORED
    info.file_size = size
    return info


def archive_results(workdir, output, build_path, reconciliation_path, driver_path):
    """Create an exclusive locally verified archive/parts; make no remote claim."""
    workdir, output = Path(workdir), Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError("Refusing to overwrite an existing archive output directory")
    if output.resolve() == workdir.resolve() or workdir.resolve() in output.resolve().parents:
        raise CustodyError("Archive output must be outside the worker evidence directory")
    verified = verify_envelope(workdir)
    identity, provenance = verify_identity(workdir, verified, Path(build_path),
                                          Path(reconciliation_path), Path(driver_path))
    entries = {WORKER_PREFIX + "/" + name: dict(row, origin="worker")
               for name, row in verified.items()}
    entries.update({name: {"raw": raw, "bytes": len(raw), "sha256": sha256(raw), "origin": "provenance"}
                    for name, raw in provenance.items()})
    output.mkdir(parents=True, exist_ok=False)
    archive_path = output / ARCHIVE_NAME
    try:
        with zipfile.ZipFile(archive_path, "x", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
            for name, row in sorted(entries.items()):
                raw = row["raw"] if "raw" in row else regular_bytes(row["path"])
                if len(raw) != row["bytes"] or sha256(raw) != row["sha256"]:
                    raise CustodyError("Evidence changed between validation and archive writing")
                archive.writestr(zip_info(name, len(raw)), raw)
        # Validate the archive's content independently of its file-level digest.
        with zipfile.ZipFile(archive_path) as archive:
            if archive.testzip() is not None or archive.namelist() != sorted(entries):
                raise CustodyError("Archive member set/order or CRC validation failed")
            for name in archive.namelist():
                if sha256(archive.read(name)) != entries[name]["sha256"]:
                    raise CustodyError("Archive member SHA-256 validation failed")
        archive_hash, archive_bytes, parts = hashlib.sha256(), 0, []
        with archive_path.open("rb") as source:
            while raw := source.read(PART_BYTES):
                part_name = ARCHIVE_NAME + f".part{len(parts) + 1:04d}"
                part_path = output / part_name
                with part_path.open("xb") as part:
                    part.write(raw)
                archive_hash.update(raw)
                archive_bytes += len(raw)
                parts.append({"name": part_name, "bytes": len(raw), "sha256": sha256(raw),
                              "git_blob_sha1": hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()})
        joined_hash, joined_bytes = hashlib.sha256(), 0
        for part in parts:
            raw = regular_bytes(output / part["name"])
            if len(raw) != part["bytes"] or sha256(raw) != part["sha256"]:
                raise CustodyError("Written archive part failed validation")
            joined_hash.update(raw)
            joined_bytes += len(raw)
        if joined_hash.hexdigest() != archive_hash.hexdigest() or joined_bytes != archive_bytes:
            raise CustodyError("Reassembled parts do not reproduce the archive")
        manifest = {
            "schema": "cog021-local-evidence-archive-v1", "identity": identity,
            "local_archive_verified": True, "remote_custody_verified": False,
            "remote_custody_status": "NOT_VERIFIED_BY_THIS_TOOL",
            "scientific_acceptance": "NOT_DETERMINED_BY_ARCHIVER",
            "archive": {"name": ARCHIVE_NAME, "bytes": archive_bytes, "sha256": archive_hash.hexdigest(),
                        "format": "ZIP_STORED; sorted members; fixed 1980 timestamp and 0644 mode",
                        "member_count": len(entries)},
            "part_bytes": PART_BYTES, "parts": parts,
            "members": [{"name": name, **{key: row[key] for key in ("bytes", "sha256", "origin")}}
                        for name, row in sorted(entries.items())],
            "restore": "Concatenate parts in listed order; verify archive byte count and SHA-256 before extracting.",
        }
        (output / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n")
        return manifest
    except BaseException as error:
        # Preserve an incomplete archive for diagnosis; never emit a success manifest.
        (output / "INCOMPLETE.json").write_bytes(canonical_json({
            "local_archive_verified": False, "error_type": type(error).__name__,
            "remote_custody_verified": False,
        }))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--build-receipt", type=Path, required=True)
    parser.add_argument("--launch-reconciliation", type=Path, required=True)
    parser.add_argument("--provider-driver", type=Path, required=True)
    args = parser.parse_args()
    result = archive_results(args.workdir, args.output, args.build_receipt,
                             args.launch_reconciliation, args.provider_driver)
    print(json.dumps({"archive": result["archive"], "parts": len(result["parts"]),
                      "local_archive_verified": True, "remote_custody_verified": False}, indent=2))


if __name__ == "__main__":
    main()
