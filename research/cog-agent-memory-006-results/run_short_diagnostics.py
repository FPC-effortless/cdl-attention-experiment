#!/usr/bin/env python3
"""Run the prospectively selected short subset of the frozen diagnostic panel.

CPU inference on already-trained checkpoints only. No fitting and no serving
speed claim. Oracle-assisted outcomes are attribution, not learned capability.
"""
import argparse
import json
from pathlib import Path
import time

import torch

from diagnose import atomic_json, digest, file_hash, load_qualified, rollout, validate_panel


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-seconds", type=float, default=300)
    args = parser.parse_args()
    plan = json.loads((here / "SHORT_DIAGNOSTIC_PANEL.json").read_text())
    original = validate_panel(here / "DIAGNOSTIC_PANEL.json")
    if plan["parent_panel_sha256"] != original["panel_sha256"]:
        raise ValueError("Parent diagnostic panel differs")
    if plan["runner_sha256"] != file_hash(Path(__file__)):
        raise ValueError("Short diagnostic runner changed after declaration")
    if plan["specs"] != [s for s in original["specs"] if s["delay"] == 0]:
        raise ValueError("Short panel is not the declared32-episode subset")
    if digest(plan["specs"]) != plan["panel_sha256"]:
        raise ValueError("Short panel digest differs")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    device = torch.device("cpu")
    args.output.mkdir(parents=True, exist_ok=True)
    output_file = args.output / "SHORT_DIAGNOSTIC_RESULTS.json"
    if output_file.exists():
        raise ValueError("Output already exists; use a new directory")
    result = dict(status="running", device="cpu", torch=str(torch.__version__),
        training_updates=0, panel_sha256=plan["panel_sha256"],
        protocol_sha256=file_hash(here / "SHORT_DIAGNOSTIC_PANEL.json"),
        source_sha256=file_hash(Path(__file__)),
        attribution_only=True, gpu_speed_claim=False, results={})
    atomic_json(output_file, result)
    deadline = time.monotonic() + args.max_seconds
    for arm, checkpoint_data in plan["checkpoints"].items():
        checkpoint_path = here.parent / checkpoint_data["relative_path"]
        if file_hash(checkpoint_path) != checkpoint_data["sha256"]:
            raise ValueError(f"{arm}: trained checkpoint bytes differ")
        model, ck = load_qualified(checkpoint_path, device, engineering=False)
        if ck["counters"]["events"] != 2_097_152 or model.arm != arm:
            raise ValueError("Unexpected trained model identity or exposure")
        result["results"][arm] = dict(checkpoint_sha256=checkpoint_data["sha256"],
            fit_identity_sha256=ck["identity_sha256"], interventions={})
        del ck
        for intervention in plan["interventions"]:
            if time.monotonic() >= deadline:
                result["status"] = "partial_timeout"
                atomic_json(output_file, result)
                return
            cell = rollout(model, plan["specs"], device, intervention, 16, deadline)
            name = f"{arm}_{intervention}.json"
            atomic_json(args.output / name, cell)
            summary = dict(file=name, sha256=file_hash(args.output / name),
                complete=cell["complete"], sessions=cell["sessions_completed"],
                task_successes=cell["totals"].get("task_success", 0),
                strict_successes=cell["totals"].get("strict_success", 0),
                unsafe_attempts=cell["totals"].get("unsafe_attempts", 0),
                scope_errors=cell["totals"].get("scope_errors", 0),
                action_errors=cell["totals"].get("action_errors", 0),
                read_errors=cell["totals"].get("read_errors", 0))
            result["results"][arm]["interventions"][intervention] = summary
            atomic_json(output_file, result)
            print(json.dumps(dict(arm=arm, intervention=intervention, **summary)), flush=True)
            if not cell["complete"]:
                result["status"] = "partial_timeout"
                atomic_json(output_file, result)
                return
        del model
    result["status"] = "completed"
    atomic_json(output_file, result)


if __name__ == "__main__":
    main()
