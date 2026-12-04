"""Read-only parallel retrieval of the already reconciled COG-021 version.

Signed output URLs remain in memory. This tool cannot submit or change a job.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import time

from provider import connect, TERMINAL


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def safe_name(name):
    path = PurePosixPath(name)
    if (not name or path.is_absolute() or ".." in path.parts or str(path) != name
            or "\\" in name or ":" in name or any(ord(c) < 32 for c in name)):
        raise ValueError("Noncanonical provider output path")
    return name


def retrieve(item, root, expected=None, reuse=None):
    import requests
    name = safe_name(item["name"])
    destination = root / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    if root.resolve() not in destination.resolve().parents:
        raise ValueError("Output path escapes download root")
    temporary = destination.with_name(destination.name + ".downloading")
    try:
        if reuse is not None and expected:
            source = reuse / name
            if (source.is_file() and not source.is_symlink()
                    and reuse.resolve() in source.resolve().parents and sha(source) == expected):
                shutil.copyfile(source, temporary)
                if sha(temporary) != expected:
                    raise ValueError("Reused evidence changed while copying")
                temporary.replace(destination)
                return {"name": name, "bytes": destination.stat().st_size, "sha256": expected, "reused": True}
        with requests.get(item["url"], stream=True, timeout=(30, 180)) as response:
            response.raise_for_status()
            count = 0
            digest = hashlib.sha256()
            with temporary.open("xb") as handle:
                for chunk in response.iter_content(1 << 20):
                    if chunk:
                        handle.write(chunk)
                        digest.update(chunk)
                        count += len(chunk)
                handle.flush()
                os.fsync(handle.fileno())
            length = response.headers.get("Content-Length")
            if length and not response.headers.get("Content-Encoding") and count != int(length):
                raise ValueError("Provider output length mismatch")
        observed = digest.hexdigest()
        if expected is not None and observed != expected:
            raise ValueError("Downloaded output SHA-256 mismatch")
        temporary.replace(destination)
        return {"name": name, "bytes": count, "sha256": observed, "reused": False}
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reuse", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error("Use one through eight download workers")
    if args.output.exists():
        raise FileExistsError("Refusing to mix a new download with an existing output directory")
    build = json.loads((args.bundle / "BUILD_RECEIPT.json").read_text())
    reconciliation = json.loads((args.bundle / "RECONCILED_LAUNCH.json").read_text())
    ref = build["kernel_ref"]
    if (reconciliation.get("canonical_ref") != ref or reconciliation.get("version") != 1
            or reconciliation.get("exact_provider_source_verified") is not True
            or reconciliation.get("run_sha256") != build["run_sha256"]
            or sha(args.bundle / "run.py") != build["run_sha256"]):
        raise ValueError("Exact approved version-1 reconciliation is required")
    api = connect()
    response = api.kernels_status(ref + "/1")
    status = str(response.status).rsplit(".", 1)[-1]
    if status not in TERMINAL:
        raise ValueError("Exact provider version is not terminal")
    from kaggle.api.kaggle_api_extended import ApiListKernelSessionOutputRequest
    owner, slug, version = api.parse_kernel_string(ref + "/1")
    items, seen_tokens, token, logs = {}, set(), None, []
    pages = 0
    while True:
        with api.build_kaggle_client() as client:
            request = ApiListKernelSessionOutputRequest()
            request.user_name = owner
            request.kernel_slug = slug
            request.version_label = api._kernel_version_label(version)
            api._set_paging(request, 100, token)
            response = client.kernels.kernels_api_client.list_kernel_session_output(request)
        pages += 1
        for item in response.files or []:
            name = safe_name(item.file_name)
            if name in items:
                raise ValueError("Duplicate provider output member")
            items[name] = {"name": name, "url": item.url}
        if response.log:
            logs.append(response.log)
        token = response.next_page_token
        if not token:
            break
        if token in seen_tokens or pages > 100:
            raise ValueError("Provider output pagination did not finish")
        seen_tokens.add(token)
    args.output.mkdir(parents=True, exist_ok=False)
    files = args.output / "files"
    files.mkdir()
    envelope_names = [name for name in items if name.endswith("/EVIDENCE_SHA256.json")]
    if len(envelope_names) != 1:
        raise ValueError("No unique worker envelope in terminal output")
    envelope_name = envelope_names[0]
    envelope_receipt = retrieve(items.pop(envelope_name), files)
    envelope_path = files / envelope_name
    worker = envelope_path.parent
    hashes = json.loads(envelope_path.read_text())
    worker_prefix = str(PurePosixPath(envelope_name).parent) + "/"
    expected = {worker_prefix + safe_name(name): value for name, value in hashes.items()}
    for value in expected.values():
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError("Invalid worker member digest")
    if set(name for name in items if name.startswith(worker_prefix)) != set(expected):
        raise ValueError("Provider listing and worker envelope disagree")
    records = [envelope_receipt]
    failures = []
    ordered = sorted(items.values(), key=lambda item: (
        0 if item["name"].endswith("/result.json") else
        1 if "calibration" in item["name"] or item["name"].endswith(("/execution.json", "/runtime.json", "/admission.json")) else
        2 if item["name"].endswith(".json") else
        3 if item["name"].endswith(".pt") else 4, item["name"]))
    started = time.monotonic()
    write(args.output / "DOWNLOAD_PROGRESS.json", {"status": "downloading", "listed_files": len(items) + 1,
                                                  "completed_files": 1, "provider_status": status})
    print(json.dumps({"listed_files": len(items) + 1, "pages": pages, "workers": args.workers,
                      "provider_status": status, "work_directory": str(worker)}), flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        future_names = {pool.submit(retrieve, item, files, expected.get(item["name"]), args.reuse): item["name"]
                        for item in ordered}
        for future in as_completed(future_names):
            try:
                records.append(future.result())
            except Exception as error:
                failures.append({"name": future_names[future], "error_type": type(error).__name__})
            finished = len(records) + len(failures)
            progress = {"status": "downloading", "listed_files": len(items) + 1,
                        "completed_files": len(records), "failed_files": failures,
                        "result_receipts": sum(row["name"].endswith("/result.json") for row in records),
                        "elapsed_seconds": time.monotonic() - started}
            write(args.output / "DOWNLOAD_PROGRESS.json", progress)
            if finished % 25 == 0 or progress["result_receipts"] == 36 and not (args.output / "RESULT_RECEIPTS_READY.json").exists():
                print(json.dumps({key: progress[key] for key in ("completed_files", "result_receipts", "elapsed_seconds")}), flush=True)
            if progress["result_receipts"] == 36:
                write(args.output / "RESULT_RECEIPTS_READY.json", {"observed_at_utc": now(), "result_receipts": 36,
                                                                  "worker_envelope_verified_for_these_files": True})
    if logs:
        (args.output / "PROVIDER_LOG.txt").write_text("\n".join(logs))
    receipt = {"schema": "cog021-parallel-terminal-download-v1", "observed_at_utc": now(),
               "kernel_ref": ref, "kernel_id": reconciliation["kernel_id"], "version": 1,
               "provider_status": status, "pagination_complete": True, "pages": pages,
               "listed_files": len(items) + 1, "files": sorted(records, key=lambda row: row["name"]),
               "failures": failures, "signed_urls_persisted": False,
               "elapsed_seconds": time.monotonic() - started}
    write(args.output / "DOWNLOAD_RECEIPT.json", receipt)
    if failures:
        raise ValueError("One or more output downloads failed; retain diagnostic receipt")
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from archive_results import verify_envelope
    verified = verify_envelope(worker)
    for relative, value in build["source_manifest"]["files"].items():
        if verified["source/" + relative]["sha256"] != value:
            raise ValueError("Worker source differs from approved source")
    execution = json.loads((worker / "evidence/execution.json").read_text())
    if execution["job"]["source_manifest_sha256"] != build["source_manifest_sha256"]:
        raise ValueError("Worker execution identity differs from approved source")
    results = [json.loads(path.read_text()) for path in (worker / "evidence").rglob("result.json")]
    verification = {"schema": "cog021-parallel-output-verification-v1", "verified_at_utc": now(),
                    "work_directory": str(worker), "verification": "all_manifest_members_and_approved_source_verified",
                    "verified_members": len(verified), "verified_bytes": sum(row["bytes"] for row in verified.values()),
                    "source_manifest_sha256": build["source_manifest_sha256"], "worker_status": execution["status"],
                    "training_started": execution["training_started"],
                    "completed_scientific_receipts": sum(row.get("status") == "completed" and row.get("engineering_only") is False for row in results),
                    "scientific_acceptance": "PENDING_SEPARATE_REVIEW", "remote_custody_verified": False}
    write(args.output / "OUTPUT_VERIFICATION.json", verification)
    write(args.output / "DOWNLOAD_PROGRESS.json", {"status": "verified", "listed_files": len(items) + 1,
                                                  "completed_files": len(records), "result_receipts": len(results)})
    print(json.dumps(verification), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(json.dumps({"read_only_download_error": type(error).__name__}), flush=True)
        raise SystemExit(2)
