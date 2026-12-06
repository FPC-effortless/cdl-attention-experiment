"""Read-only recovery of the accepted Nigeria pilot, exact kernel/version only.

Default invocation verifies the local bundle. --recover reads provider state and
downloads a bounded allowlist into a fresh, private destination. No provider
mutation, retry, cancellation, cache download, URL serialization or zip extraction.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import time
from urllib.parse import urlsplit
import zipfile

from launch_kaggle import ContractError, IMAGE, connect, now, sha, verify, write_json

HERE = Path(__file__).resolve().parent
REF = "eweewee2/woyengi-nigeria-pilot-001-20261206-38f6e325e715"
KERNEL_ID = 150011758
VERSION = "v1"
DRIVER_SHA256 = "6ced946d76e30b547a3fb078ee3c421e9e577182cbbd45f3d5ca756a35a83bf8"
PREFIX = "nigeria_pilot_001/"
MAX_PAGES = 20
MAX_FILES = 256
MAX_FILE_BYTES = 16 * 1024 * 1024
MAX_MANIFEST_BYTES = 1024 * 1024
MAX_TOTAL_BYTES = 64 * 1024 * 1024
MAX_SECONDS = 600
TERMINAL = {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCELED", "CANCELLED"}
ROOT_FILES = {
    "JOB.json", "execution.json", "host_environment.json", "dependency_install.log",
    "dependency_install.json", "target_package_versions.json", "host_error.json",
    "OUTPUT_MANIFEST.json", "evidence.zip", "qwen3_1_7b_supervisor.log",
    "hypa_llama3_1_8b_supervisor.log", "sources/run_baseline.py",
    "sources/pilot_dev.jsonl", "sources/model_pins.json",
}
MODEL_FILES = {
    "environment.json", "model_info.json", "run_config.json", "selected_dataset.jsonl",
    "worker.log", "worker_status.json", "progress.json", "predictions.jsonl",
    "choice_predictions.jsonl", "report.json",
}


def allowed_relative(name):
    if not isinstance(name, str) or len(name) > 250 or "\\" in name or "\x00" in name:
        return False
    path = PurePosixPath(name)
    if path.is_absolute() or str(path) != name or any(p in {"", ".", ".."} for p in path.parts):
        return False
    if name in ROOT_FILES:
        return True
    parts = name.split("/")
    if parts[0] not in {"qwen3_1_7b", "hypa_llama3_1_8b"}:
        return False
    if len(parts) == 2 and parts[1] in MODEL_FILES:
        return True
    return (len(parts) == 3 and parts[1] == "examples"
            and re.fullmatch(r"\d{6}\.json", parts[2]) is not None
            and int(parts[2][:6]) < 48)


def safe_error(error):
    code = getattr(getattr(error, "response", None), "status_code", None)
    return {"error_type": type(error).__name__,
            "http_status": code if type(code) is int else None}


def request(cls):
    result = cls()
    result.user_name, result.kernel_slug = REF.split("/")
    result.version_label = VERSION
    return result


def identity(client, build):
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
    response = client.get_kernel(request(ApiGetKernelRequest))
    meta, blob = response.metadata, response.blob
    source = blob.source.encode("utf-8")
    result = {"observed_at_utc": now(), "requested_version_label": VERSION,
              "ref": meta.ref.removeprefix("/code/"), "kernel_id": meta.id,
              "current_version_number": vars(meta).get("_current_version_number"),
              "is_private": vars(meta).get("_is_private"),
              "enable_gpu": vars(meta).get("_enable_gpu"),
              "enable_internet": vars(meta).get("_enable_internet"),
              "machine_shape": meta.machine_shape, "docker_image": meta.docker_image,
              "source_sha256": sha(source)}
    expected = {"ref": REF, "kernel_id": KERNEL_ID, "current_version_number": 1,
                "is_private": True, "enable_gpu": True, "enable_internet": True,
                "machine_shape": "NvidiaTeslaT4", "docker_image": IMAGE,
                "source_sha256": build["run_sha256"]}
    if any(result.get(k) != v or type(result.get(k)) is not type(v) for k, v in expected.items()):
        raise ContractError("Exact kernel/version/source identity not confirmed")
    return result


def provider_status(client):
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelSessionStatusRequest
    response = client.get_kernel_session_status(request(ApiGetKernelSessionStatusRequest))
    value = str(response.status).rsplit(".", 1)[-1]
    if not re.fullmatch(r"[A-Z_]+", value):
        raise ContractError("Unrecognized provider status representation")
    # Error strings can contain signed addresses. Keep only their length/hash.
    failure = (response.failure_message or "").encode("utf-8")
    return {"observed_at_utc": now(), "requested_version_label": VERSION,
            "status": value, "terminal": value in TERMINAL,
            "failure_message_bytes": len(failure),
            "failure_message_sha256": sha(failure) if failure else None,
            "failure_message_text_retained": False}


def check_deadline(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError("Read-only recovery deadline reached")


def save_bytes(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def list_outputs(client, destination, deadline, accounting):
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    rows, seen_names, seen_tokens, log_hashes = {}, set(), set(), set()
    token, pages, skipped = None, [], 0
    for number in range(1, MAX_PAGES + 1):
        check_deadline(deadline)
        query = request(ApiListKernelSessionOutputRequest)
        query.page_size = 100
        if token:
            query.page_token = token
        response = client.list_kernel_session_output(query)
        batch = response.files or []
        if len(seen_names) + len(batch) > MAX_FILES:
            raise ContractError("Provider output count exceeds recovery bound")
        for item in batch:
            name = item.file_name if item is not None else None
            if not isinstance(name, str) or name in seen_names:
                raise ContractError("Missing or repeated provider output identity")
            seen_names.add(name)
            if not name.startswith(PREFIX) or not allowed_relative(name[len(PREFIX):]):
                skipped += 1
                continue
            rows[name[len(PREFIX):]] = item.url  # Never serialize this mapping.
        log = (response.log or "").encode("utf-8")
        if len(log) > MAX_FILE_BYTES:
            raise ContractError("Provider log exceeds file limit")
        log_hash = sha(log)
        if log and log_hash not in log_hashes:
            accounting["bytes"] += len(log)
            if accounting["bytes"] > MAX_TOTAL_BYTES:
                raise ContractError("Recovery byte limit exceeded")
            save_bytes(destination / "provider" / f"log_page_{number:04d}.txt", log)
            log_hashes.add(log_hash)
        token = response.next_page_token
        pages.append({"page": number, "file_count": len(batch),
                      "has_next_page": bool(token), "provider_log_sha256": log_hash if log else None})
        if not token:
            return rows, {"pagination_complete": True, "pages": pages,
                          "listed_file_count": len(seen_names), "allowed_file_count": len(rows),
                          "skipped_out_of_scope_count": skipped,
                          "signed_urls_retained": False, "page_tokens_retained": False}
        if token in seen_tokens:
            raise ContractError("Repeated provider output cursor")
        seen_tokens.add(token)
    raise ContractError("Output pagination did not complete within bound")


def validate_download_url(url):
    parsed = urlsplit(url)
    host = parsed.hostname or ""
    allowed = (host == "storage.googleapis.com" or host.endswith(".storage.googleapis.com")
               or host == "kaggleusercontent.com" or host.endswith(".kaggleusercontent.com"))
    if (parsed.scheme != "https" or not allowed or parsed.username or parsed.password
            or parsed.port not in {None, 443} or parsed.fragment):
        raise ContractError("Unexpected provider download transport")


def download(session, url, path, limit, deadline, accounting):
    validate_download_url(url)
    check_deadline(deadline)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    digest, count = hashlib.sha256(), 0
    # No Kaggle auth/cookies/netrc are attached to signed storage requests.
    with session.get(url, stream=True, timeout=(10, 30), allow_redirects=False) as response:
        if response.status_code != 200:
            raise ContractError("Provider file download did not return HTTP 200")
        size = response.headers.get("Content-Length")
        if size is not None and (not size.isdigit() or int(size) > limit):
            raise ContractError("Announced provider file exceeds limit")
        with partial.open("xb") as stream:
            for chunk in response.iter_content(chunk_size=65536):
                check_deadline(deadline)
                if not chunk:
                    continue
                count += len(chunk)
                accounting["bytes"] += len(chunk)
                if count > limit or accounting["bytes"] > MAX_TOTAL_BYTES:
                    raise ContractError("Streamed provider file exceeds byte limit")
                stream.write(chunk)
                digest.update(chunk)
            stream.flush()
            os.fsync(stream.fileno())
    os.link(partial, path)  # Atomic no-overwrite completion in this fresh directory.
    partial.unlink()
    return {"bytes": count, "sha256": digest.hexdigest()}


def parse_manifest(raw):
    if len(raw) > MAX_MANIFEST_BYTES:
        raise ContractError("Output manifest exceeds limit")
    manifest = json.loads(raw)
    if manifest.get("schema") != "nigeria-pilot-output-v1" or not isinstance(manifest.get("files"), list):
        raise ContractError("Unexpected output manifest schema")
    if len(manifest["files"]) > MAX_FILES:
        raise ContractError("Manifest file count exceeds limit")
    result = {}
    for entry in manifest["files"]:
        name, size, digest = entry.get("path"), entry.get("bytes"), entry.get("sha256")
        if (not allowed_relative(name) or name in {"OUTPUT_MANIFEST.json", "evidence.zip"}
                or name in result or type(size) is not int or not 0 <= size <= MAX_FILE_BYTES
                or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)):
            raise ContractError("Invalid or unscoped output manifest member")
        result[name] = {"bytes": size, "sha256": digest}
    if sum(item["bytes"] for item in result.values()) > MAX_TOTAL_BYTES:
        raise ContractError("Manifest total exceeds recovery limit")
    return result


def verify_outputs(root, artifacts, build):
    result = {"manifest_present": "OUTPUT_MANIFEST.json" in artifacts,
              "manifest_verified": False, "job_and_inputs_verified": False,
              "archive_verified": False, "archive_extracted": False}
    if result["manifest_present"]:
        entries = parse_manifest((root / "OUTPUT_MANIFEST.json").read_bytes())
        missing = sorted(set(entries) - set(artifacts))
        mismatch = sorted(name for name in entries if name in artifacts and entries[name] != artifacts[name])
        result.update(manifest_member_count=len(entries), missing_manifest_members=missing,
                      mismatched_manifest_members=mismatch,
                      unmanifested_files=sorted(set(artifacts) - set(entries) - {"OUTPUT_MANIFEST.json", "evidence.zip"}),
                      manifest_verified=not missing and not mismatch)
    required = {"sources/" + name: digest for name, digest in build["job"]["sources"].items()}
    if "JOB.json" in artifacts and all(name in artifacts for name in required):
        result["job_and_inputs_verified"] = (
            json.loads((root / "JOB.json").read_bytes()) == build["job"]
            and all(artifacts[name]["sha256"] == digest for name, digest in required.items()))
    if "evidence.zip" in artifacts:
        with zipfile.ZipFile(root / "evidence.zip") as archive:
            infos = archive.infolist()
            if (len(infos) > MAX_FILES or len({i.filename for i in infos}) != len(infos)
                    or sum(i.file_size for i in infos) > MAX_TOTAL_BYTES):
                raise ContractError("Archive count/size exceeds limit or repeats members")
            for info in infos:
                if (not allowed_relative(info.filename) or info.filename == "evidence.zip"
                        or info.is_dir() or info.flag_bits & 1
                        or stat.S_ISLNK(info.external_attr >> 16)
                        or info.file_size > MAX_FILE_BYTES):
                    raise ContractError("Unexpected archive member")
            if "OUTPUT_MANIFEST.json" not in archive.namelist():
                raise ContractError("Archive contains no output manifest")
            if archive.getinfo("OUTPUT_MANIFEST.json").file_size > MAX_MANIFEST_BYTES:
                raise ContractError("Archive manifest exceeds limit")
            raw = archive.read("OUTPUT_MANIFEST.json")
            entries = parse_manifest(raw)
            if set(entries) != set(archive.namelist()) - {"OUTPUT_MANIFEST.json"}:
                raise ContractError("Archive manifest membership mismatch")
            for name, expected in entries.items():
                digest, size = hashlib.sha256(), 0
                with archive.open(name) as stream:
                    while chunk := stream.read(65536):
                        size += len(chunk)
                        if size > MAX_FILE_BYTES:
                            raise ContractError("Inflated archive member exceeds limit")
                        digest.update(chunk)
                if {"bytes": size, "sha256": digest.hexdigest()} != expected:
                    raise ContractError("Archive member hash mismatch")
            result["archive_verified"] = True
            result["archive_manifest_matches_loose_manifest"] = (
                "OUTPUT_MANIFEST.json" in artifacts and sha(raw) == artifacts["OUTPUT_MANIFEST.json"]["sha256"])
    return result


def local_manifest(destination):
    entries = []
    for path in sorted(destination.rglob("*")):
        if path.is_file() and not path.is_symlink() and path.name != "LOCAL_MANIFEST.json":
            digest, size = hashlib.sha256(), 0
            with path.open("rb") as stream:
                while chunk := stream.read(65536):
                    size += len(chunk)
                    digest.update(chunk)
            entries.append({"path": str(path.relative_to(destination)), "bytes": size,
                            "sha256": digest.hexdigest(), "partial": path.name.endswith(".partial")})
    write_json(destination / "LOCAL_MANIFEST.json", {"schema": "nigeria-pilot-recovery-hashes-v1",
               "created_at_utc": now(), "files": entries}, exclusive=True)


def recover(api, build, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.mkdir(mode=0o700, exist_ok=False)
    deadline, accounting = time.monotonic() + MAX_SECONDS, {"bytes": 0}
    report = {"schema": "nigeria-pilot-recovery-v1", "started_at_utc": now(),
              "read_only_provider": True, "kernel_ref": REF, "kernel_id": KERNEL_ID,
              "requested_version": 1, "requested_version_label": VERSION,
              "reviewed_driver_sha256": DRIVER_SHA256, "status": "INCOMPLETE",
              "experiment_success_inferred": False, "signed_urls_retained": False,
              "downloaded": {}, "errors": [], "limits": {"pages": MAX_PAGES, "files": MAX_FILES,
              "file_bytes": MAX_FILE_BYTES, "total_bytes": MAX_TOTAL_BYTES, "seconds": MAX_SECONDS}}
    try:
        with api.build_kaggle_client() as sdk:
            client = sdk.kernels.kernels_api_client
            report["identity_before"] = identity(client, build)
            report["status_before"] = provider_status(client)
            write_json(destination / "provider" / "status_before.json", report["status_before"], exclusive=True)
            try:
                urls, report["listing"] = list_outputs(client, destination, deadline, accounting)
                import requests
                with requests.Session() as session:
                    session.trust_env = False
                    session.auth = None
                    for name in sorted(urls, key=lambda name: (name != "OUTPUT_MANIFEST.json", name)):
                        try:
                            limit = MAX_MANIFEST_BYTES if name == "OUTPUT_MANIFEST.json" else MAX_FILE_BYTES
                            details = download(session, urls[name], destination / "outputs" / "nigeria_pilot_001" / name,
                                               limit, deadline, accounting)
                            report["downloaded"][name] = details
                        except Exception as error:
                            report["errors"].append({"stage": "file_download", "path": name, **safe_error(error)})
                            if isinstance(error, (TimeoutError, ContractError)):
                                break
                report["verification"] = verify_outputs(destination / "outputs" / "nigeria_pilot_001",
                                                        report["downloaded"], build)
            except Exception as error:
                report["errors"].append({"stage": "output_recovery", **safe_error(error)})
            finally:
                report["status_after"] = provider_status(client)
                report["identity_after"] = identity(client, build)
                write_json(destination / "provider" / "status_after.json", report["status_after"], exclusive=True)
        v = report.get("verification", {})
        if (not report["errors"] and report["status_after"]["terminal"]
                and report.get("listing", {}).get("pagination_complete")
                and len(report["downloaded"]) == report["listing"]["allowed_file_count"]
                and v.get("manifest_verified") and v.get("job_and_inputs_verified")
                and v.get("archive_verified") and v.get("archive_manifest_matches_loose_manifest")
                and not v.get("unmanifested_files")):
            report["status"] = "SCOPED_ARTIFACTS_VERIFIED"
    except Exception as error:
        report["errors"].append({"stage": "provider_identity_or_status", **safe_error(error)})
    finally:
        report["finished_at_utc"] = now()
        report["received_output_bytes"] = accounting["bytes"]
        write_json(destination / "RECOVERY.json", report, exclusive=True)
        local_manifest(destination)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=HERE / "kaggle_prepared")
    parser.add_argument("--destination", type=Path)
    parser.add_argument("--recover", action="store_true", help="Perform read-only provider recovery")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        build = verify(args.bundle.resolve(), HERE, DRIVER_SHA256)
        if build["job"]["kernel_ref"] != REF:
            raise ContractError("Local bundle is not the accepted target")
        if not args.recover:
            print(json.dumps({"status": "LOCAL_CONTRACT_VERIFIED", "provider_access": False,
                              "kernel_ref": REF, "kernel_id": KERNEL_ID, "version_label": VERSION,
                              "driver_sha256": DRIVER_SHA256}))
            return 0
        if args.destination is None or args.destination.exists() or args.destination.is_symlink():
            raise ContractError("Recovery requires a fresh local destination")
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            api = connect()
            result = recover(api, build, args.destination.absolute())
        print(json.dumps({"status": result["status"], "provider_mutations": 0,
                          "kernel_id": KERNEL_ID, "version": 1,
                          "downloaded_file_count": len(result["downloaded"]),
                          "error_count": len(result["errors"]),
                          "provider_status": result.get("status_after", {}).get("status")}))
        return 0 if result["status"] == "SCOPED_ARTIFACTS_VERIFIED" else 3
    except Exception as error:
        print(json.dumps({"status": "RECOVERY_NOT_CONFIRMED", **safe_error(error)}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
