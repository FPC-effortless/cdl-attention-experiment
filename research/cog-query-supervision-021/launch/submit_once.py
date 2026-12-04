"""Verify a frozen bundle by default; --submit requests one bounded private job."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import uuid

from build import DOCKER_IMAGE, STUDY, json_bytes, source_path
from provider import ACTIVE, NOT_RUNNING, TERMINAL, connect, inspect, utc_now

HERE = Path(__file__).resolve().parent


class LaunchBlocked(ValueError):
    """A safe locally authored contract failure, containing no provider body."""


class SubmissionUncertain(RuntimeError):
    """A safe local message; provider exception text is deliberately omitted."""


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value, exclusive=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "x" if exclusive else "w"
    with path.open(mode) as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def verify(bundle, source_root, expected_run_sha256=None):
    build = json.loads((bundle / "BUILD_RECEIPT.json").read_text())
    metadata = json.loads((bundle / "kernel-metadata.json").read_text())
    sources = json.loads((bundle / "SOURCE_MANIFEST.json").read_text())
    for name in ("BUILD_RECEIPT.json", "kernel-metadata.json", "SOURCE_MANIFEST.json", "run.py"):
        if (bundle / name).is_symlink():
            raise LaunchBlocked("Bundle members must not be symlinks")
    if sha(bundle / "run.py") != build["run_sha256"] or sha(bundle / "kernel-metadata.json") != build["metadata_sha256"]:
        raise LaunchBlocked("Prepared driver or metadata changed")
    if expected_run_sha256 is not None and build["run_sha256"] != expected_run_sha256:
        raise LaunchBlocked("Prepared driver differs from reviewed SHA-256")
    tree = ast.parse((bundle / "run.py").read_text())
    assignments = [node for node in tree.body if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == "JOB" for target in node.targets)]
    if len(assignments) != 1:
        raise LaunchBlocked("Frozen driver job definition not unique")
    job = ast.literal_eval(assignments[0].value)
    if any(build.get(key) != value for key, value in job.items()):
        raise LaunchBlocked("Build receipt disagrees with embedded job")
    if (build.get("study") != STUDY or build.get("allocated_gpu_count") != 2
            or type(build.get("provider_seconds")) is not int
            or not 600 <= build["provider_seconds"] <= 5400
            or build.get("max_allocated_gpu_seconds") != 2 * build["provider_seconds"]):
        raise LaunchBlocked("Job exceeds the reviewed study/allocation envelope")
    required = {"id": build["kernel_ref"], "code_file": "run.py", "is_private": True,
                "enable_gpu": True, "enable_tpu": False, "enable_internet": False,
                "machine_shape": "NvidiaTeslaT4", "language": "python", "kernel_type": "script",
                "docker_image": DOCKER_IMAGE, "docker_image_pinning_type": "original",
                "dataset_sources": [], "kernel_sources": [], "competition_sources": [], "model_sources": []}
    if any(metadata.get(key) != value for key, value in required.items()):
        raise LaunchBlocked("Private offline T4 metadata contract changed")
    if (sources != build.get("source_manifest")
            or hashlib.sha256(json_bytes(sources)).hexdigest() != build["source_manifest_sha256"]):
        raise LaunchBlocked("Source manifest mismatch")
    for name, expected in sources["files"].items():
        if sha(source_path(source_root.resolve(), name)) != expected:
            raise LaunchBlocked("Research source changed since payload freeze")
    return build


def preflight(snapshot, build):
    if snapshot.get("inventory_pagination_complete") is not True:
        raise LaunchBlocked("Owned kernel inventory pagination is incomplete")
    if any(row["ref"] == build["kernel_ref"] for row in snapshot["owned_kernels"]):
        raise LaunchBlocked("Kernel already exists; inspect its original version instead of relaunching")
    gpu = snapshot["gpu_quota"]
    if gpu.get("pay_to_scale_enabled") is not False:
        raise LaunchBlocked("Paid scaling must be explicitly disabled")
    remaining = gpu.get("remaining_seconds")
    if type(remaining) not in (int, float) or not math.isfinite(remaining) or remaining < 0:
        raise LaunchBlocked("Free GPU quota is not a finite observed duration")
    if remaining < build["max_allocated_gpu_seconds"]:
        raise LaunchBlocked("Free GPU quota is below the complete conservative allocation")
    possible_gpu = [row for row in snapshot["owned_kernels"] if row.get("enable_gpu") is not False]
    if any(row.get("status") not in ACTIVE | TERMINAL | NOT_RUNNING | {"NOT_FOUND"}
           for row in possible_gpu):
        raise LaunchBlocked("Existing GPU kernel status is unknown")
    if sum(row["status"] in ACTIVE for row in possible_gpu) >= 2:
        raise LaunchBlocked("Two existing GPU jobs already occupy the allowed concurrent-job envelope")
    # Historical inaccessible inventory placeholders cannot authenticate live
    # sessions. If they coexist with a nonzero reservation, require explicit
    # reconciliation rather than treating them as idle or available slots.
    incomplete_identity = (snapshot.get("inventory_identity_complete") is not True
                           or any(row.get("status") == "NOT_FOUND" for row in possible_gpu))
    if (incomplete_identity
            and gpu.get("reserved_seconds") != 0):
        raise LaunchBlocked("Unavailable session identities and existing GPU reservations require reconciliation")


def check_unused_kernel(api, ref):
    """Reject an existing exact owned name without treating 403 as absence."""
    slug = ref.split("/", 1)[1]
    search_complete = False
    for page in range(1, 11):
        response = api.kernels_list_with_response(mine=True, search=slug, page=page,
                                                  page_size=100, sort_by="dateRun")
        rows = response.kernels or []
        if any(row is None or not row.ref for row in rows):
            raise LaunchBlocked("Exact-name owned search contains inaccessible entries")
        if any(row.ref == ref for row in rows):
            raise LaunchBlocked("Exact kernel already exists in owned search")
        if len(rows) < 100:
            search_complete = True
            break
    if not search_complete:
        raise LaunchBlocked("Exact-name owned search did not finish")
    try:
        api.kernels_status(ref)
    except Exception as error:
        response = getattr(error, "response", None)
        code = getattr(response, "status_code", None)
        if code == 404:
            return {"kernel_ref": ref, "direct_status_http_code": 404,
                    "observed_at_utc": utc_now(), "owned_search_exact_matches": 0,
                    "state": "not_found"}
        if isinstance(error, ValueError):
            # The official SDK intentionally conflates wrong/missing slugs and
            # inaccessible private kernels. Keep that ambiguity explicit; the
            # complete owned exact-name search and unique source-hash suffix
            # are the duplicate guard, followed by a required version-1 receipt.
            return {"kernel_ref": ref, "observed_at_utc": utc_now(),
                    "owned_search_exact_matches": 0,
                    "direct_status": "missing_or_inaccessible",
                    "state": "not_listed_in_complete_owned_exact_search"}
        raise LaunchBlocked("Exact kernel status lookup failed unexpectedly") from None
    raise LaunchBlocked("Exact kernel already exists; reconcile its previous job")


def submit(bundle, source_root, expected_run_sha256, api=None, attempt_directory=None):
    if not re.fullmatch(r"[0-9a-f]{64}", expected_run_sha256 or ""):
        raise LaunchBlocked("Submission requires the reviewed driver SHA-256")
    build = verify(bundle, source_root, expected_run_sha256)
    attempt_directory = attempt_directory or HERE / "attempts"
    attempt_path = attempt_directory / (build["kernel_ref"].replace("/", "__") + ".json")
    if attempt_path.exists() or (bundle / "SUBMISSION_ATTEMPT.json").exists():
        raise FileExistsError("A submission attempt already exists; reconcile provider state without retry")
    api = api or connect()
    configured_owner = getattr(api, "config_values", {}).get(getattr(api, "CONFIG_NAME_USER", "username"))
    if configured_owner and configured_owner != build["kernel_ref"].split("/", 1)[0]:
        raise LaunchBlocked("Configured account does not match the prepared kernel owner")
    snapshot = inspect(api)
    preflight(snapshot, build)
    snapshot["exact_target_lookup"] = check_unused_kernel(api, build["kernel_ref"])
    # A repository-adjacent receipt must not publish unrelated private notebook
    # references. The full inventory is used in memory; this compact receipt
    # retains only the decision evidence and this explicitly selected target.
    write_json(bundle / "PRE_SUBMISSION.json", {
        "schema": "cog021-pre-submission-v1", "observed_at_utc": snapshot["observed_at_utc"],
        "gpu_quota": snapshot["gpu_quota"],
        "visible_kernel_count": len(snapshot["owned_kernels"]),
        "active_latest_version_count": len(snapshot["active_latest_versions"]),
        "unresolved_saved_status_count": len(snapshot["unknown_latest_versions"]),
        "redacted_inventory_row_count": len(snapshot["redacted_inventory_rows"]),
        "inventory_pagination_complete": snapshot["inventory_pagination_complete"],
        "exact_target_lookup": snapshot["exact_target_lookup"],
        "slot_count_scope": snapshot["slot_count_scope"],
    })
    # Freeze the exact two outgoing files before the attempt record and network mutation.
    with tempfile.TemporaryDirectory(prefix="cog021-submit-") as temporary:
        staged = Path(temporary)
        for name, expected in (("run.py", build["run_sha256"]),
                               ("kernel-metadata.json", build["metadata_sha256"])):
            raw = (bundle / name).read_bytes()
            if hashlib.sha256(raw).hexdigest() != expected:
                raise LaunchBlocked("Prepared file changed during launch preparation")
            (staged / name).write_bytes(raw)
        verify(bundle, source_root, expected_run_sha256)
        attempt = {"schema": "cog021-submission-attempt-v1", "attempt_id": str(uuid.uuid4()),
                   "created_at_utc": utc_now(), "kernel_ref": build["kernel_ref"],
                   "run_sha256": build["run_sha256"],
                   "source_manifest_sha256": build["source_manifest_sha256"],
                   "provider_seconds": build["provider_seconds"],
                   "max_allocated_gpu_seconds": build["max_allocated_gpu_seconds"],
                   "free_gpu_seconds_observed": snapshot["gpu_quota"]["remaining_seconds"],
                   "automatic_retry_permitted": False}
        # Exclusive durable identity precedes the request; retained even after interruption.
        write_json(attempt_path, attempt, exclusive=True)
        write_json(bundle / "SUBMISSION_ATTEMPT.json", attempt, exclusive=True)
        try:
            response = api.kernels_push(str(staged), timeout=str(build["provider_seconds"]),
                                        acc="NvidiaTeslaT4", no_run=False)
        except BaseException as error:
            write_json(bundle / "UNCERTAIN_SUBMISSION.json", {
                "attempt_id": attempt["attempt_id"], "observed_at_utc": utc_now(),
                "error_type": type(error).__name__, "automatic_retry_permitted": False,
                "next_action": "Read exact kernel inventory/status and reconcile this attempt; do not resubmit."})
            raise SubmissionUncertain("Submission outcome uncertain; no retry is permitted") from None
    # Kaggle's save response uses /code/owner/slug in some SDK versions.
    # Preserve that raw path and normalize only this known literal prefix.
    canonical_ref = response.ref
    if isinstance(canonical_ref, str) and canonical_ref.startswith("/code/"):
        canonical_ref = canonical_ref[len("/code/"):]
    result = {"schema": "cog021-launch-receipt-v1", "attempt_id": attempt["attempt_id"],
              "observed_at_utc": utc_now(), "ref": response.ref, "url": response.url,
              "canonical_ref": canonical_ref,
              "kernel_id": response.kernel_id, "version_number": response.version_number,
              "error_reported": bool(response.error), "run_sha256": build["run_sha256"],
              "provider_seconds": build["provider_seconds"],
              "max_allocated_gpu_seconds": build["max_allocated_gpu_seconds"],
              "automatic_retry_permitted": False}
    result["accepted"] = bool(not response.error and response.kernel_id and response.version_number
                              and response.version_number == 1 and canonical_ref == build["kernel_ref"])
    write_json(bundle / "LAUNCH_RECEIPT.json", result, exclusive=True)
    if not result["accepted"]:
        raise SubmissionUncertain("Provider did not confirm this exact job; preserve and reconcile the attempt")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, default=HERE.parent)
    parser.add_argument("--expected-run-sha256")
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    if args.submit:
        result = submit(args.bundle, args.source_root, args.expected_run_sha256)
    else:
        checked = verify(args.bundle, args.source_root, args.expected_run_sha256)
        result = {"verified": True, "submitted": False, "kernel_ref": checked["kernel_ref"],
                  "run_sha256": checked["run_sha256"],
                  "max_allocated_gpu_seconds": checked["max_allocated_gpu_seconds"]}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        # Provider errors can contain request context; print only safe local contract errors.
        safe_message = str(error) if isinstance(error, (LaunchBlocked, SubmissionUncertain, FileExistsError)) else None
        print(json.dumps({"status": "blocked_or_uncertain", "error_type": type(error).__name__,
                          "message": safe_message, "automatic_retry_permitted": False}))
        raise SystemExit(2)
