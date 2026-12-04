"""Read-only Kaggle inspection. Credentials stay in the configured SDK store."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import math
from pathlib import Path

ACTIVE = {"QUEUED", "RUNNING", "CANCEL_REQUESTED"}
TERMINAL = {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCELED", "CANCELLED"}
NOT_RUNNING = {"NEW_SCRIPT"}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def connect():
    # Import here: local build/verification never authenticates implicitly.
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.args = []  # Never enable verbose HTTP/header logging.
    api.authenticate()
    return api


def finite_seconds(duration):
    result = float(duration.total_seconds())
    if not math.isfinite(result) or result < 0:
        raise ValueError("Invalid provider duration")
    return result


def quota_snapshot(api):
    response = api.quota_view()
    quota = response.gpu_quota
    if quota is None:
        raise ValueError("GPU quota not returned")
    allowed = finite_seconds(quota.total_time_allowed)
    used = finite_seconds(quota.time_used)
    reserved = finite_seconds(quota.time_reserved)
    refresh = response.quota_refresh_time
    if refresh is not None and refresh.tzinfo is None:
        refresh = refresh.replace(tzinfo=timezone.utc)
    return {
        "observed_at_utc": utc_now(),
        "allowed_seconds": allowed,
        "used_seconds": used,
        "reserved_seconds": reserved,
        "remaining_seconds": max(0.0, allowed - used - reserved),
        "pay_to_scale_enabled": quota.is_pay_to_scale_enabled,
        "quota_refresh_at_utc": refresh.isoformat() if refresh is not None else None,
    }


def owned_kernels(api):
    rows, tokens, page_token, page = {}, set(), None, 1
    redacted_rows = []
    used_cursor = False
    for _ in range(100):
        response = api.kernels_list_with_response(
            mine=True, page_size=100, sort_by="dateRun", page_token=page_token,
            page=None if page_token else page,
        )
        batch = response.kernels or []
        for kernel in batch:
            if kernel is None:
                redacted_rows.append({"page": page, "kind": "null_row"})
                continue
            if not kernel.ref:
                # The API returns inaccessible [Private Notebook] placeholders.
                # Preserve their existence; never invent a ref or infer privacy
                # from nullable SDK fields that expose false defaults.
                redacted_rows.append({"page": page, "kind": "missing_reference",
                                      "last_run_time": str(kernel.last_run_time)})
                continue
            rows[kernel.ref] = {
                "ref": kernel.ref,
                "is_private": vars(kernel).get("_is_private"),
                "enable_gpu": vars(kernel).get("_enable_gpu"),
                "machine_shape": kernel.machine_shape,
                "current_version_number": vars(kernel).get("_current_version_number"),
                "last_run_time": str(kernel.last_run_time),
            }
        page_token = response.next_page_token
        if page_token:
            used_cursor = True
            if page_token in tokens:
                raise ValueError("Repeated provider inventory cursor")
            tokens.add(page_token)
        elif used_cursor or len(batch) < 100:
            return list(rows.values()), redacted_rows
        else:
            page += 1
    raise ValueError("Provider inventory incomplete after page limit")


def status_snapshot(api, ref):
    try:
        response = api.kernels_status(ref)
        status = str(response.status).rsplit(".", 1)[-1]
        return {"ref": ref, "status": status,
                "failure_reported": bool(response.failure_message)}
    except Exception as error:
        # Do not emit error strings, URLs, headers, tokens or response bodies.
        code = getattr(getattr(error, "response", None), "status_code", None)
        return {"ref": ref, "status": "NOT_FOUND" if code == 404 else "UNKNOWN",
                "error_type": type(error).__name__, "http_status": code}


def inspect(api, extra_refs=()):
    inventory, redactions = owned_kernels(api)
    refs = sorted({row["ref"] for row in inventory} | set(extra_refs))
    # Client builds a separate requests session per call; these are read-only.
    with ThreadPoolExecutor(max_workers=4) as pool:
        statuses = list(pool.map(lambda ref: status_snapshot(api, ref), refs))
    index = {row["ref"]: row for row in statuses}
    for row in inventory:
        row.update(index[row["ref"]])
    return {
        "schema": "cog021-provider-inspection-v1",
        "observed_at_utc": utc_now(),
        "read_only": True,
        "inventory_pagination_complete": True,
        "inventory_identity_complete": not redactions,
        "redacted_inventory_rows": redactions,
        "gpu_quota": quota_snapshot(api),
        "owned_kernels": inventory,
        "extra_statuses": [index[ref] for ref in extra_refs],
        "active_latest_versions": [row for row in inventory if row["status"] in ACTIVE],
        "unknown_latest_versions": [row for row in inventory
                                    if row["status"] not in ACTIVE | TERMINAL | NOT_RUNNING],
        "slot_count_scope": "Latest saved kernel versions only; older concurrent versions and interactive sessions are not enumerated by this API.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--extra-ref", action="append", default=[])
    args = parser.parse_args()
    result = inspect(connect(), args.extra_ref)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"gpu_quota": result["gpu_quota"],
                      "active_latest_versions": result["active_latest_versions"],
                      "unknown_count": len(result["unknown_latest_versions"]),
                      "extra_statuses": result["extra_statuses"],
                      "inspected_kernels": len(result["owned_kernels"]),
                      "redacted_inventory_rows": len(result["redacted_inventory_rows"]),
                      "slot_count_scope": result["slot_count_scope"]}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(json.dumps({"read_only_probe_failed": type(error).__name__}))
        raise SystemExit(2)
