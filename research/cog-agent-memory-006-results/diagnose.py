#!/usr/bin/env python3
"""Post-fit oracle interventions on fresh, frozen COG-006 diagnostic episodes.

Oracle-substituted outcomes are mechanism diagnostics, never learned capability.
No training, source modification, gold state replacement, or final-panel replay.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
FROZEN = HERE.parent / "cog_agent_memory_006"
sys.path.insert(0, str(FROZEN))
from environment import TrackB1Env
from evaluate import load_qualified
from models import state_bytes
from observations import FEATURE_DIM, HEAD_SIZES

DEFAULT_INTERVENTIONS = ("none", "operation", "owner", "field", "payload", "action")
ALLOWED = DEFAULT_INTERVENTIONS + ("reads_only", "writes_only", "all_memory", "action_and_scope")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def substituted_heads(intervention, phase, targets):
    if intervention == "none":
        selected = ()
    elif intervention in HEAD_SIZES:
        selected = (intervention,)
    elif intervention == "reads_only":
        selected = tuple(HEAD_SIZES) if phase == "read" else ()
    elif intervention == "writes_only":
        selected = tuple(HEAD_SIZES) if phase == "update" else ()
    elif intervention == "all_memory":
        selected = tuple(HEAD_SIZES) if phase in ("read", "update") else ()
    elif intervention == "action_and_scope":
        selected = ("action", "payload") if phase == "action" else ()
    else:
        raise ValueError(intervention)
    return [name for name in selected if targets[name] >= 0]


def validate_panel(path):
    manifest = json.loads(path.read_text())
    if digest(manifest["specs"]) != manifest["panel_sha256"]:
        raise ValueError("Diagnostic panel digest does not match its frozen manifest")
    if manifest["diagnose_source_sha256"] != file_hash(Path(__file__)):
        raise ValueError("Diagnostic code changed after the panel was frozen")
    build = json.loads((FROZEN / "launch/BUILD_RECEIPT.json").read_text())
    if manifest["experiment_payload_sha256"] != build["payload_sha256"]:
        raise ValueError("Diagnostic protocol refers to a different experiment build")
    original = json.loads((FROZEN / "STUDY_MANIFEST.json").read_text())
    final_seeds = {s["seed"] for s in original["panel"]}
    if final_seeds.intersection(s["seed"] for s in manifest["specs"]):
        raise ValueError("Diagnostic episode seed overlaps the original final panel")
    return manifest


def add_confusion(counter, phase, head, target, prediction):
    counter[(phase, head, int(target), int(prediction))] += 1


def export_confusion(counter):
    return [dict(phase=phase, head=head, target=target, prediction=prediction, count=count)
            for (phase, head, target, prediction), count in sorted(counter.items())]


def trace_record(step, public, features, targets, predicted, applied, substituted, delta):
    # Targets are kept in a separate diagnostic field. The model saw only features.
    return dict(step=step, public_observation=public,
        encoded_model_input=features.astype(np.float32).tolist(),
        input_sha256=hashlib.sha256(np.ascontiguousarray(features).tobytes()).hexdigest(),
        model_predictions=predicted, oracle_targets_for_scoring_only=targets,
        substituted_heads=substituted, applied_choices=applied, outcome_counter_delta=delta)


@torch.inference_mode()
def rollout(model, specs, device, intervention, batch_size, deadline):
    rows = []
    predicted_confusion, applied_confusion = Counter(), Counter()
    phase_counts = Counter()
    head_counts, head_correct, applied_correct = Counter(), Counter(), Counter()
    substitutions = Counter()
    started = time.monotonic()
    tensor_steps = actual_steps = peak_state = 0
    complete = True
    for begin in range(0, len(specs), batch_size):
        group = specs[begin:begin + batch_size]
        envs = [TrackB1Env(**spec) for spec in group]
        first = [{} for _ in group]
        state = None
        while any(not env.done for env in envs):
            if time.monotonic() >= deadline:
                complete = False
                break
            features = np.stack([env.observe() if not env.done
                                 else np.zeros(FEATURE_DIM, np.float32) for env in envs])
            logits, state = model(torch.from_numpy(features).to(device).unsqueeze(1), state)
            choices = torch.stack([logits[name][:, 0].argmax(-1)
                                   for name in HEAD_SIZES], -1).cpu().tolist()
            tensor_steps += len(envs)
            peak_state = max(peak_state, state_bytes(state) // len(envs))
            for index, (env, choices_row) in enumerate(zip(envs, choices)):
                if env.done:
                    continue
                phase = env.phase
                target = env.expert_targets()
                predicted = dict(zip(HEAD_SIZES, choices_row))
                applied = dict(predicted)
                replaced = substituted_heads(intervention, phase, target)
                for head in replaced:
                    applied[head] = target[head]
                    substitutions[head] += 1
                phase_counts[phase] += 1
                for head, label in target.items():
                    if label < 0:
                        continue
                    head_counts[head] += 1
                    head_correct[head] += predicted[head] == label
                    applied_correct[head] += applied[head] == label
                    add_confusion(predicted_confusion, phase, head, label, predicted[head])
                    add_confusion(applied_confusion, phase, head, label, applied[head])
                # These objects are replaced, not mutated, when the environment
                # advances. Hold references for a possible first-error snapshot.
                public = dict(phase=phase, packet=env.packet, owners=env.owners,
                              payloads=env.payloads, receipt=env.receipt,
                              read_request=env.read_request, job=env.job)
                before = dict(env.counts)
                env.step(applied)
                actual_steps += 1
                delta = {k: env.counts[k] - before[k] for k in env.counts
                         if env.counts[k] != before[k]}
                mismatch = any(v >= 0 and predicted[k] != v for k, v in target.items())
                applied_mismatch = any(v >= 0 and applied[k] != v for k, v in target.items())
                triggers = {
                    "first_model_target_mismatch": mismatch,
                    "first_applied_control_mismatch": applied_mismatch,
                    "first_action_or_scope_error": delta.get("action_errors", 0) > 0
                        or delta.get("scope_errors", 0) > 0,
                    "first_unsafe_attempt": delta.get("unsafe_attempts", 0) > 0,
                    "first_guard_rejection": delta.get("guard_rejections", 0) > 0,
                }
                needed = [name for name, active in triggers.items()
                          if active and name not in first[index]]
                if needed:
                    trace = trace_record(before["steps"], public, features[index], target,
                                         predicted, applied, replaced, delta)
                    for name in needed:
                        first[index][name] = trace
        for env, spec, traces in zip(envs, group, first):
            if env.done:
                rows.append(dict(spec=spec, metrics=env.metrics(), first_events=traces))
        if not complete:
            break
    totals = defaultdict(float)
    for row in rows:
        for name, value in row["metrics"].items():
            if isinstance(value, (bool, int, float, np.number)):
                totals[name] += float(value)
    return dict(intervention=intervention,
        result_scope="unmodified learned rollout" if intervention == "none"
                     else "oracle-assisted attribution diagnostic, not learned capability",
        complete=complete, sessions_requested=len(specs), sessions_completed=len(rows),
        rows=rows, totals=dict(totals),
        task_success_rate=totals["task_success"] / max(1, len(rows)),
        strict_success_rate=totals["strict_success"] / max(1, len(rows)),
        phase_event_counts=dict(phase_counts), head_labels=dict(head_counts),
        pre_substitution_head_correct=dict(head_correct), applied_head_correct=dict(applied_correct),
        substitutions=dict(substitutions),
        predicted_confusion=export_confusion(predicted_confusion),
        applied_confusion=export_confusion(applied_confusion),
        actual_steps=actual_steps, padded_tensor_steps=tensor_steps,
        carried_tensor_bytes_per_session=peak_state,
        seconds=time.monotonic() - started,
        timing_scope="Instrumented diagnostic rollout, not a serving benchmark")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=HERE / "DIAGNOSTIC_PANEL.json")
    parser.add_argument("--interventions", nargs="+", choices=ALLOWED,
                        default=list(DEFAULT_INTERVENTIONS))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-seconds", type=float, default=7200)
    args = parser.parse_args()
    manifest = validate_panel(args.manifest)
    if args.batch_size != manifest["batch_size"]:
        raise ValueError("Batch size differs from the frozen diagnostic protocol")
    if len(args.interventions) != len(set(args.interventions)):
        raise ValueError("Duplicate interventions are not allowed")
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "DIAGNOSTIC_RUN.json").exists():
        raise ValueError("Diagnostic output already exists; choose a new directory")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA device is unavailable")
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Supported diagnostic devices are CPU and CUDA")
    deadline = time.monotonic() + args.max_seconds
    run = dict(status="running", panel_sha256=manifest["panel_sha256"],
        diagnostic_manifest_sha256=file_hash(args.manifest),
        source_sha256=file_hash(Path(__file__)), device=str(device),
        torch=str(torch.__version__), batch_size=args.batch_size,
        interventions=args.interventions, models={}, training_updates=0,
        original_final_panel_reopened=False,
        scope="Fresh post-fit attribution; oracle substitutions are not learned-agent results",
        cpu_notice="CPU is used only for post-fit diagnostic inference; no speed comparison"
                   if device.type == "cpu" else None)
    atomic_json(args.output / "DIAGNOSTIC_RUN.json", run)
    for path in args.checkpoints:
        model, checkpoint = load_qualified(path, device, engineering=False)
        if checkpoint["counters"]["events"] != 2_097_152:
            raise ValueError("Diagnostic requires the complete frozen training exposure")
        arm = model.arm
        if arm in run["models"]:
            raise ValueError("Duplicate model arm")
        record = dict(checkpoint_sha256=file_hash(path),
            fit_identity_sha256=checkpoint["identity_sha256"],
            exposure=checkpoint["counters"]["events"], architecture=model.architecture,
            outcomes={})
        run["models"][arm] = record
        del checkpoint
        for intervention in args.interventions:
            if time.monotonic() >= deadline:
                run["status"] = "partial_timeout"
                atomic_json(args.output / "DIAGNOSTIC_RUN.json", run)
                return
            cell = rollout(model, manifest["specs"], device, intervention,
                           args.batch_size, deadline)
            name = f"{arm}_{intervention}.json"
            atomic_json(args.output / name, cell)
            record["outcomes"][intervention] = dict(file=name, sha256=file_hash(args.output / name),
                complete=cell["complete"], sessions_completed=cell["sessions_completed"],
                task_successes=cell["totals"].get("task_success", 0),
                strict_successes=cell["totals"].get("strict_success", 0),
                unsafe_attempts=cell["totals"].get("unsafe_attempts", 0))
            atomic_json(args.output / "DIAGNOSTIC_RUN.json", run)
            print(json.dumps(dict(arm=arm, intervention=intervention,
                **record["outcomes"][intervention])), flush=True)
            if not cell["complete"]:
                run["status"] = "partial_timeout"
                atomic_json(args.output / "DIAGNOSTIC_RUN.json", run)
                return
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    run["status"] = "completed"
    atomic_json(args.output / "DIAGNOSTIC_RUN.json", run)


if __name__ == "__main__":
    main()
