"""Bounded local collection through an existing read-only exact-job monitor.

This process never submits, retries, cancels, or mutates a provider job.
It retains terminal downloads for a later scientific review.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

TERMINAL = {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCELED", "CANCELLED"}


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--monitor-script", type=Path, required=True)
    parser.add_argument("--monitor-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--maximum-seconds", type=int, default=7200)
    args = parser.parse_args()
    if not 1 <= args.maximum_seconds <= 7200:
        parser.error("Collection is bounded to at most two hours")
    if hashlib.sha256(args.monitor_script.read_bytes()).hexdigest() != args.monitor_sha256:
        parser.error("Read-only monitor does not match the inspected source")
    args.output.mkdir(parents=True, exist_ok=True)
    lock = args.output / "COLLECTOR_LOCK.json"
    with lock.open("x") as handle:
        json.dump({"pid": os.getpid(), "started_at_utc": now()}, handle)
    receipt = {"started_at_utc": now(), "pid": os.getpid(), "status": "collecting",
               "read_only_provider_access": True, "provider_submission_allowed": False,
               "monitor_sha256": args.monitor_sha256, "maximum_seconds": args.maximum_seconds,
               "polls": 0, "consecutive_read_errors": 0}
    receipt_path = args.output / "COLLECTOR_STATUS.json"
    deadline = time.monotonic() + args.maximum_seconds
    try:
        while time.monotonic() < deadline:
            if hashlib.sha256(args.monitor_script.read_bytes()).hexdigest() != args.monitor_sha256:
                raise RuntimeError("Inspected read-only monitor changed")
            try:
                result = subprocess.run([sys.executable, "-B", str(args.monitor_script), "--download"],
                                        capture_output=True, text=True, timeout=300)
                # The inspected monitor emits only sanitized observations/errors.
                with (args.output / "COLLECTOR_OBSERVATIONS.jsonl").open("a") as handle:
                    handle.write(json.dumps({"observed_at_utc": now(), "returncode": result.returncode,
                                             "stdout": result.stdout}) + "\n")
                receipt["consecutive_read_errors"] = 0 if result.returncode == 0 else receipt["consecutive_read_errors"] + 1
                receipt["last_monitor_returncode"] = result.returncode
            except subprocess.TimeoutExpired:
                receipt["consecutive_read_errors"] += 1
                receipt["last_monitor_returncode"] = None
                receipt["last_monitor_error"] = "TimeoutExpired"
            receipt["polls"] += 1
            receipt["updated_at_utc"] = now()
            latest_path = args.output / "LATEST_STATUS.json"
            if latest_path.is_file():
                latest = json.loads(latest_path.read_text())
                receipt["latest_provider_observation"] = latest
                if latest.get("status") in TERMINAL:
                    verification = args.output / "OUTPUT_VERIFICATION.json"
                    if verification.is_file() and receipt.get("last_monitor_returncode") == 0:
                        evidence = json.loads(verification.read_text())
                        verified = evidence.get("verification") == "all_manifest_members_and_approved_source_verified"
                        receipt.update(status="terminal_output_collected" if verified else "terminal_evidence_incomplete", output_verification=str(verification),
                                       scientific_acceptance="PENDING_SEPARATE_REVIEW")
                        save(receipt_path, receipt)
                        print(json.dumps(receipt), flush=True)
                        return
            if receipt["consecutive_read_errors"] >= 3:
                receipt["status"] = "read_only_collection_blocked"
                break
            save(receipt_path, receipt)
            time.sleep(min(55, max(0, deadline - time.monotonic())))
        else:
            receipt["status"] = "collection_window_finished"
    except BaseException as error:
        receipt.update(status="collector_stopped", error_type=type(error).__name__)
        raise
    finally:
        receipt["updated_at_utc"] = now()
        save(receipt_path, receipt)
        lock.unlink(missing_ok=True)
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
