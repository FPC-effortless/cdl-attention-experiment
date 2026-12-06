"""Verify by default; optionally inspect, submit once, or reconcile exact version 1."""
from __future__ import annotations
import argparse
import ast
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import re
import tempfile
import uuid
import zlib
from build_kaggle import FILES, IMAGE, MODEL_PINS, canonical, read_sources, sha

HERE = Path(__file__).resolve().parent
ACTIVE = {"QUEUED", "RUNNING", "CANCEL_REQUESTED"}
INACTIVE = {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCELED", "CANCELLED", "NEW_SCRIPT"}
SDK = {"kaggle": "2.2.5", "kagglesdk": "0.1.39"}
SDK_FILES = {
    ("kaggle", "kaggle/api/kaggle_api_extended.py"): "87fac121033a45f689803b62ae5bdfe879b094ae540a55902a46bb6cd5359b4d",
    ("kagglesdk", "kagglesdk/kernels/services/kernels_api_service.py"): "3c4fa4f570648333d71d170c6b357d6a7baae3df86d38583d86fa6fa20c79b02",
    ("kagglesdk", "kagglesdk/kaggle_http_client.py"): "80e93a26faa3e861bf5a3f41177d730ef3d0795769f152bce62f3d8098c7347a",
}


class ContractError(ValueError):
    pass


class SubmissionUncertain(RuntimeError):
    pass


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value, exclusive=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x" if exclusive else "w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def verify(bundle, source_root, expected=None):
    for name in ("run.py", "kernel-metadata.json", "BUILD_RECEIPT.json"):
        if (bundle / name).is_symlink() or not (bundle / name).is_file():
            raise ContractError("Bundle requires ordinary files")
    build = json.loads((bundle / "BUILD_RECEIPT.json").read_text())
    raw = (bundle / "run.py").read_bytes()
    meta_raw = (bundle / "kernel-metadata.json").read_bytes()
    if sha(raw) != build["run_sha256"] or sha(meta_raw) != build["metadata_sha256"]:
        raise ContractError("Frozen driver or metadata hash mismatch")
    if expected is not None and expected != sha(raw):
        raise ContractError("Driver differs from reviewed SHA256")
    assignments = {}
    for node in ast.parse(raw).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ("JOB", "PAYLOAD_B85"):
                if node.targets[0].id in assignments:
                    raise ContractError("Repeated embedded identity assignment")
                assignments[node.targets[0].id] = ast.literal_eval(node.value)
    job = assignments.get("JOB")
    if job != build.get("job"):
        raise ContractError("Embedded job and build receipt disagree")
    fixed = {"schema": "woyengi-nigeria-pilot-kaggle-v1", "provider_seconds": 1800,
             "allocated_gpu_count": 2, "max_allocated_gpu_seconds": 3600,
             "save_reserve_seconds": 120, "model_wall_seconds": 650,
             "training": False, "inference_only": True, "used_device": "cuda:0",
             "sequential_models": True, "internet": True, "is_private": True,
             "pay_to_scale_permitted": False, "docker_image": IMAGE}
    if any(job.get(k) != v or type(job.get(k)) is not type(v) for k, v in fixed.items()):
        raise ContractError("Nigeria inference/allocation contract changed")
    if job["models"] != [{"repo_id": k, "revision": v} for k, v in MODEL_PINS.items()]:
        raise ContractError("Model identities/order changed")
    payload = zlib.decompress(base64.b85decode(assignments["PAYLOAD_B85"]))
    embedded = json.loads(payload)
    sources = read_sources(source_root)
    if embedded != sources or sha(payload) != job["payload_sha256"]:
        raise ContractError("Embedded inputs differ from reviewed local inputs")
    if job["sources"] != {k: sha(v.encode()) for k, v in sources.items()}:
        raise ContractError("Source manifest mismatch")
    meta = json.loads(meta_raw)
    required = {"id": job["kernel_ref"], "code_file": "run.py", "language": "python",
                "kernel_type": "script", "is_private": True, "enable_gpu": True,
                "enable_tpu": False, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
                "docker_image": IMAGE, "docker_image_pinning_type": "original",
                "dataset_sources": [], "kernel_sources": [], "competition_sources": [], "model_sources": []}
    if any(meta.get(k) != v for k, v in required.items()):
        raise ContractError("Private online two-T4 metadata contract changed")
    if not re.fullmatch(r"eweewee2/[a-z0-9-]+", job["kernel_ref"]):
        raise ContractError("Unexpected target owner/reference")
    return build


def check_sdk():
    for package, version in SDK.items():
        if importlib.metadata.version(package) != version:
            raise ContractError("Installed Kaggle SDK differs from reviewed version")
    for (package, filename), expected in SDK_FILES.items():
        path = Path(importlib.metadata.distribution(package).locate_file(filename))
        if sha(path.read_bytes()) != expected:
            raise ContractError("Installed Kaggle submission source differs from reviewed bytes")
    return {"versions": SDK, "submission_retry_policy": "one SaveKernel call; reviewed plain Session.send",
            "source_sha256": {filename: digest for (_, filename), digest in SDK_FILES.items()}}


def connect():
    check_sdk()
    # Normal external Kaggle configuration is used; never inspect or print secrets.
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.args = []
        api.authenticate()
    owner = getattr(api, "config_values", {}).get(getattr(api, "CONFIG_NAME_USER", "username"))
    if owner != "eweewee2":
        raise ContractError("Authenticated SDK username does not match approved owner")
    return api


def duration(value):
    result = float(value.total_seconds())
    if not math.isfinite(result) or result < 0:
        raise ContractError("Invalid provider quota duration")
    return result


def status(api, ref):
    try:
        r = api.kernels_status(ref)
        return str(r.status).rsplit(".", 1)[-1]
    except Exception as error:
        code = getattr(getattr(error, "response", None), "status_code", None)
        return "NOT_FOUND" if code == 404 else "UNKNOWN"


def inspect_provider(api, job):
    response = api.quota_view()
    q = response.gpu_quota
    if q is None:
        raise ContractError("Provider returned no GPU quota")
    quota = {"allowed_seconds": duration(q.total_time_allowed), "used_seconds": duration(q.time_used),
             "reserved_seconds": duration(q.time_reserved), "pay_to_scale_enabled": q.is_pay_to_scale_enabled}
    quota["remaining_seconds"] = max(0.0, quota["allowed_seconds"] - quota["used_seconds"] - quota["reserved_seconds"])
    rows, redacted, token, seen, page, cursor_used = {}, 0, None, set(), 1, False
    for _ in range(100):
        response = api.kernels_list_with_response(mine=True, page_size=100, sort_by="dateRun",
                                                  page_token=token, page=None if token else page)
        batch = response.kernels or []
        for kernel in batch:
            if kernel is None or not kernel.ref:
                redacted += 1
                continue
            rows[kernel.ref] = {"ref": kernel.ref, "enable_gpu": vars(kernel).get("_enable_gpu")}
        token = response.next_page_token
        if token:
            cursor_used = True
            if token in seen:
                raise ContractError("Repeated provider inventory cursor")
            seen.add(token)
        elif cursor_used or len(batch) < 100:
            break
        else:
            page += 1
    else:
        raise ContractError("Provider inventory pagination incomplete")
    with ThreadPoolExecutor(max_workers=4) as pool:
        values = list(pool.map(lambda ref: status(api, ref), rows))
    for row, state in zip(rows.values(), values):
        row["status"] = state
    possible = [r for r in rows.values() if r["enable_gpu"] is not False]
    active = sum(r["status"] in ACTIVE for r in possible)
    missing = sum(r["status"] == "NOT_FOUND" for r in possible)
    unknown = sum(r["status"] not in ACTIVE | INACTIVE | {"NOT_FOUND"} for r in possible)
    summary = {"observed_at_utc": now(), "read_only": True, "quota": quota,
               "visible_kernel_count": len(rows), "redacted_identity_count": redacted,
               "possible_gpu_active_latest_count": active, "missing_status_count": missing,
               "unknown_status_count": unknown, "target_already_listed": job["kernel_ref"] in rows,
               "unresolved_identity_or_status_count": redacted + missing + unknown,
               "missing_status_interpretation": "HTTP 404 remains unavailable/unknown, never terminal or idle",
               "slot_scope": "latest saved versions; older or interactive sessions are not fully enumerated"}
    # Never persist unrelated inventory refs.
    if summary["target_already_listed"]:
        raise ContractError("Target already exists; reconcile, never submit it again")
    if quota["pay_to_scale_enabled"] is not False:
        raise ContractError("Paid scaling must be explicitly disabled")
    if quota["remaining_seconds"] < job["max_allocated_gpu_seconds"]:
        raise ContractError("Insufficient free quota for the complete conservative allocation")
    if active >= 2 or unknown:
        raise ContractError("Active or unknown GPU jobs prevent safe admission")
    if (redacted or missing) and quota["reserved_seconds"] != 0:
        raise ContractError("Unresolved session identities coexist with GPU reservations")
    slug = job["kernel_ref"].split("/", 1)[1]
    for page in range(1, 11):
        found = api.kernels_list_with_response(mine=True, search=slug, page=page, page_size=100, sort_by="dateRun")
        batch = found.kernels or []
        if any(r is None or not r.ref for r in batch):
            raise ContractError("Exact-name owned search has unavailable identities")
        if any(r.ref == job["kernel_ref"] for r in batch):
            raise ContractError("Exact target already exists")
        if len(batch) < 100:
            break
    else:
        raise ContractError("Exact-name owned search did not finish")
    try:
        api.kernels_status(job["kernel_ref"])
    except Exception as error:
        code = getattr(getattr(error, "response", None), "status_code", None)
        if code != 404 and not isinstance(error, ValueError):
            raise ContractError("Exact target status lookup failed unexpectedly") from None
        summary["target_status"] = "not_found" if code == 404 else "missing_or_inaccessible_but_absent_in_complete_owned_search"
    else:
        raise ContractError("Exact target is already known to provider")
    return summary


def reconcile(api, bundle, build):
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
    owner, slug = build["job"]["kernel_ref"].split("/")
    request = ApiGetKernelRequest()
    request.user_name, request.kernel_slug = owner, slug
    request.version_label = api._kernel_version_label("1")
    with api.build_kaggle_client() as client:
        response = client.kernels.kernels_api_client.get_kernel(request)
    meta, blob = response.metadata, response.blob
    ref = meta.ref.removeprefix("/code/")
    actual = {"ref": ref, "kernel_id": meta.id,
              "current_version_number": vars(meta).get("_current_version_number"),
              "is_private": vars(meta).get("_is_private"), "enable_gpu": vars(meta).get("_enable_gpu"),
              "enable_internet": vars(meta).get("_enable_internet"),
              "machine_shape": meta.machine_shape, "docker_image": meta.docker_image,
              "run_sha256": sha(blob.source.encode("utf-8"))}
    accepted = actual["ref"] == build["job"]["kernel_ref"] and actual["kernel_id"] and (
        actual["current_version_number"] == 1 and actual["is_private"] is True
        and actual["enable_gpu"] is True and actual["enable_internet"] is True
        and actual["machine_shape"] == "NvidiaTeslaT4" and actual["docker_image"] == IMAGE
        and actual["run_sha256"] == build["run_sha256"])
    receipt = {"observed_at_utc": now(), "requested_version": 1, "accepted": bool(accepted),
               "provider": actual, "read_only": True}
    path = bundle / ("RECONCILIATION_" + uuid.uuid4().hex + ".json")
    write_json(path, receipt, exclusive=True)
    if not accepted:
        raise ContractError("Exact version-1 source and private execution metadata are not confirmed")
    return receipt


def submit(api, bundle, source_root, build, expected, attempts):
    if not re.fullmatch(r"[0-9a-f]{64}", expected or ""):
        raise ContractError("Submission requires reviewed driver SHA256")
    job = build["job"]
    attempt_path = attempts / (job["kernel_ref"].replace("/", "__") + ".json")
    if attempt_path.exists() or (bundle / "SUBMISSION_ATTEMPT.json").exists():
        raise ContractError("Prior attempt exists; reconcile provider state without retry")
    preflight = inspect_provider(api, job)
    write_json(bundle / "PRE_SUBMISSION.json", preflight)
    with tempfile.TemporaryDirectory(prefix="nigeria-submit-") as directory:
        stage = Path(directory)
        for name, digest in (("run.py", build["run_sha256"]), ("kernel-metadata.json", build["metadata_sha256"])):
            raw = (bundle / name).read_bytes()
            if sha(raw) != digest:
                raise ContractError("Bundle changed while staging")
            (stage / name).write_bytes(raw)
        verify(bundle, source_root, expected)
        attempt = {"schema": "nigeria-pilot-submission-attempt-v1", "attempt_id": uuid.uuid4().hex,
                   "created_at_utc": now(), "kernel_ref": job["kernel_ref"], "run_sha256": expected,
                   "provider_seconds": 1800, "max_allocated_gpu_seconds": 3600,
                   "automatic_retry_permitted": False, "sdk": check_sdk()}
        write_json(attempt_path, attempt, exclusive=True)
        write_json(bundle / "SUBMISSION_ATTEMPT.json", attempt, exclusive=True)
        try:
            response = api.kernels_push(str(stage), timeout="1800", acc="NvidiaTeslaT4", no_run=False)
        except BaseException as error:
            write_json(bundle / "UNCERTAIN_SUBMISSION.json", {
                "attempt_id": attempt["attempt_id"], "observed_at_utc": now(),
                "error_type": type(error).__name__, "automatic_retry_permitted": False}, exclusive=True)
            raise SubmissionUncertain("Submission outcome uncertain; reconcile exact version 1 without retry") from None
    ref = response.ref.removeprefix("/code/") if isinstance(response.ref, str) else None
    receipt = {"observed_at_utc": now(), "attempt_id": attempt["attempt_id"], "canonical_ref": ref,
               "kernel_id": response.kernel_id, "version_number": response.version_number,
               "error_reported": bool(response.error), "run_sha256": expected,
               "automatic_retry_permitted": False}
    receipt["accepted"] = bool(not response.error and response.kernel_id
                               and response.version_number == 1 and ref == job["kernel_ref"])
    write_json(bundle / "LAUNCH_RECEIPT.json", receipt, exclusive=True)
    if not receipt["accepted"]:
        raise SubmissionUncertain("Provider response did not confirm exact target version 1; do not retry")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, default=HERE)
    parser.add_argument("--expected-run-sha256")
    parser.add_argument("--attempt-directory", type=Path, default=HERE / "launch_attempts")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--inspect", action="store_true")
    mode.add_argument("--submit", action="store_true")
    mode.add_argument("--reconcile", action="store_true")
    args = parser.parse_args()
    build = verify(args.bundle, args.source_root, args.expected_run_sha256)
    if args.submit and not re.fullmatch(r"[0-9a-f]{64}", args.expected_run_sha256 or ""):
        raise ContractError("Submission requires reviewed driver SHA256")
    if args.submit or args.inspect or args.reconcile:
        api = connect()
        if args.submit:
            result = submit(api, args.bundle, args.source_root, build, args.expected_run_sha256, args.attempt_directory)
        elif args.reconcile:
            result = reconcile(api, args.bundle, build)
        else:
            result = inspect_provider(api, build["job"])
    else:
        result = {"verified": True, "submitted": False, "kernel_ref": build["job"]["kernel_ref"],
                  "run_sha256": build["run_sha256"], "max_allocated_gpu_seconds": 3600}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        if isinstance(error, SystemExit):
            raise
        print(json.dumps({"status": "BLOCKED_OR_UNCERTAIN", "error_type": type(error).__name__,
                          "message": str(error) if isinstance(error, (ContractError, SubmissionUncertain)) else None,
                          "automatic_retry_permitted": False}))
        raise SystemExit(2)

