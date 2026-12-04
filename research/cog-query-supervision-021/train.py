"""Prospective 36-fit UNIFIED-020 query-supervision continuation.

CUDA is required for scientific fits. --engineering permits only bounded local
correctness work and labels every resulting receipt as engineering evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import random
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch.nn import functional as F

from data import MAX_QUERY_LENGTH, PAD_ID, VOCAB_SIZE, make_batch, make_family_batch
from models import make_model, parameter_count

FAMILIES = ("cog", "delta", "gru", "attention")
FRACTIONS = (0.0, 0.05, 1.0)
SEEDS = (10007, 10009, 10037)
STEPS, BATCH_SIZE = 2700, 32
PANELS = ("test_seen", "test_held_pairs", "test_held_layouts", "test_joint")
ROOT = Path(__file__).resolve().parent


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)


def configure(seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    if str(device).startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required but unavailable")
        torch.cuda.set_device(device)
        torch.cuda.manual_seed(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def environment(device):
    return {"python": platform.python_version(), "torch": str(torch.__version__),
            "numpy": str(np.__version__), "device": str(device),
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device) if str(device).startswith("cuda") else None,
            "precision": "float32", "tf32": False, "deterministic": True}


def source_manifest():
    paths = sorted(p for p in ROOT.rglob("*") if p.is_file()
                   and p.suffix in (".py", ".json", ".md")
                   and "__pycache__" not in p.parts
                   and "evidence" not in p.parts and "launch" not in p.parts)
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def tensor_digest(state):
    digest = hashlib.sha256()
    for key, value in sorted(state.items()):
        if not isinstance(value, torch.Tensor):
            continue
        value = value.detach().cpu().contiguous()
        digest.update(key.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def batch_digest(digest, batch):
    # CPU generator bytes only. No asynchronous tensor copies enter this digest.
    for name in ("k", "v", "tokens", "values", "contributors"):
        value = getattr(batch, name).detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(value.numpy().tobytes())


def loss_for(model, batch):
    out = model(batch.k, batch.v, batch.tokens)
    answer = F.cross_entropy(out["values"].flatten(0, 1), batch.values.flatten())
    aggregate = F.cross_entropy(out["aggregate"], batch.aggregate)
    selected = batch.label_mask
    # Normalize by supplied labels, not by all episodes: label scarcity is not
    # silently conflated with an auxiliary-weight reduction.
    auxiliary = out["support"].sum() * 0.0
    if selected.any():
        auxiliary = F.cross_entropy(out["support"][selected].flatten(0, 1),
                                    batch.contributors[selected].flatten())
    total = answer + aggregate + 0.5 * auxiliary
    return total, {"answer": answer.detach(), "aggregate": aggregate.detach(),
                   "auxiliary": auxiliary.detach()}


def update(model, optimizer, batch):
    optimizer.zero_grad(set_to_none=True)
    loss, parts = loss_for(model, batch)
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite loss")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return loss.detach(), parts, norm.detach()


def model_for(family, seed, device):
    return make_model(family, seed, VOCAB_SIZE, PAD_ID, MAX_QUERY_LENGTH, 24000).to(device)


@torch.no_grad()
def evaluate(model, seed, device, family_count=256, panels=PANELS):
    model.eval()
    results = {}
    for records in (8, 16):
        for panel in panels:
            complete, base_ok, all_answers, aggregates = [], [], 0, 0
            support_ok, input_hash = 0, hashlib.sha256()
            for offset in range(0, family_count, 32):
                amount = min(32, family_count - offset)
                view_ok = []
                for view in range(5):
                    batch = make_family_batch(seed * 100000 + offset, amount,
                                              records, panel, view).to(device)
                    out = model(batch.k, batch.v, batch.tokens)
                    pred = out["values"].argmax(-1)
                    good = (pred == batch.values).all(-1)
                    view_ok.append(good)
                    all_answers += int((pred == batch.values).sum())
                    aggregates += int((out["aggregate"].argmax(-1) == batch.aggregate).sum())
                    if view == 0:
                        base_ok.extend(good.cpu().tolist())
                        support_ok += int((out["support"].argmax(-1) == batch.contributors).all(-1).sum())
                    batch_digest(input_hash, batch)
                complete.extend(torch.stack(view_ok).all(0).cpu().tolist())
            results[f"{records}_{panel}"] = {
                "families": family_count, "views_per_family": 5,
                "complete_families": sum(complete), "base_exact": sum(base_ok),
                "individual_correct": all_answers, "individual_total": family_count * 10,
                "aggregate_correct": aggregates, "aggregate_total": family_count * 5,
                "support_pair_correct_base": support_ok,
                "family_success": complete, "base_success": base_ok,
                "input_sha256": input_hash.hexdigest(),
            }
    return results


def save_checkpoint(path, model, optimizer, metadata):
    payload = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
               "torch_rng": torch.get_rng_state(), "metadata": metadata}
    if next(model.parameters()).is_cuda:
        payload["cuda_rng"] = torch.cuda.get_rng_state(next(model.parameters()).device)
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_fit(family, fraction, seed, args, deadline):
    configure(seed, args.device)
    identity = f"{family}_labels{int(fraction * 100):03d}_seed{seed}"
    folder = Path(args.output) / identity
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "result.json").exists() or (folder / "STARTED.json").exists():
        raise RuntimeError(f"Existing fit identity refuses automatic retry: {identity}")
    model = model_for(family, seed, args.device)
    init_sha = tensor_digest(model.state_dict())
    metadata = {"study": "COG-QUERY-SUPERVISION-021", "family": family,
                "label_fraction": fraction, "seed": seed, "steps": args.steps,
                "batch_size": args.batch_size, "parameters": parameter_count(model),
                "initial_state_sha256": init_sha, "environment": environment(args.device),
                "engineering_only": bool(args.engineering), "source": source_manifest()}
    auxiliary_parameters = sum(parameter.numel() for name, parameter in model.named_parameters()
                               if name.startswith(("block.support_keys.", "block.support_reads.")))
    metadata.update({"auxiliary_only_parameters": auxiliary_parameters,
                     "inference_active_parameters": metadata["parameters"] - auxiliary_parameters,
                     "parameter_matching_basis": "all trainable parameters including auxiliary heads",
                     "support_kind": model.support_kind})
    write_json(folder / "STARTED.json", metadata)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    data_hash, mask_hash, trace = hashlib.sha256(), hashlib.sha256(), []
    labels, tokens, clipped = 0, 0, 0
    start, train_seconds = time.monotonic(), 0.0
    if str(args.device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(args.device)
    for step in range(args.steps):
        if time.monotonic() > deadline - 60:
            partial = {**metadata, "status": "budget_interrupted", "completed_steps": step,
                       "supplied_label_episodes": labels, "history_exposures": step * args.batch_size}
            save_checkpoint(folder / "interrupted.pt", model, optimizer, partial)
            write_json(folder / "result.json", partial)
            raise TimeoutError(f"Budget stopped {identity}; no shortened-fit scientific score")
        cpu = make_batch(seed, step, args.batch_size, 8, "train", fraction)
        batch_digest(data_hash, cpu)
        mask_hash.update(cpu.label_mask.numpy().tobytes())
        labels += int(cpu.label_mask.sum())
        tokens += int((cpu.tokens != PAD_ID).sum())
        batch = cpu.to(args.device)
        model.train()
        sync(args.device)
        t0 = time.perf_counter()
        loss, parts, norm = update(model, optimizer, batch)
        sync(args.device)
        train_seconds += time.perf_counter() - t0
        clipped += int(norm > 1.0)
        if step == 0 or (step + 1) % 150 == 0 or step + 1 == args.steps:
            row = {"step": step + 1, "loss": float(loss), "gradient_norm": float(norm),
                   **{name: float(value) for name, value in parts.items()}}
            trace.append(row)
            write_json(folder / "training_trace.json", trace)
        if step + 1 == 900 and args.steps > 900:
            save_checkpoint(folder / "step_00900.pt", model, optimizer,
                            {**metadata, "completed_steps": 900, "endpoint": "fixed intermediate; no test selection"})
    training_wall = time.monotonic() - start
    final_meta = {**metadata, "completed_steps": args.steps,
                  "history_exposures": args.steps * args.batch_size,
                  "packed_record_presentations": args.steps * args.batch_size * 8,
                  "query_token_presentations": tokens, "supplied_label_episodes": labels,
                  "supplied_contributor_targets": 2 * labels,
                  "training_data_sha256": data_hash.hexdigest(),
                  "supervision_mask_sha256": mask_hash.hexdigest(),
                  "clipped_updates": clipped, "optimizer": "AdamW", "lr": 0.003,
                  "weight_decay": 0.01, "clip_norm": 1.0,
                  "training_compute_seconds": train_seconds,
                  "training_wall_seconds": training_wall}
    checkpoint = folder / "terminal.pt"
    ck_sha = save_checkpoint(checkpoint, model, optimizer, final_meta)
    scores = evaluate(model, seed, args.device, args.eval_families)
    restored = model_for(family, seed, args.device)
    restored.load_state_dict(torch.load(checkpoint, map_location=args.device, weights_only=True)["model"])
    replay = evaluate(restored, seed, args.device, args.eval_families)
    if replay != scores:
        raise AssertionError("Restored checkpoint did not reproduce all count/prediction receipts")
    from benchmark import benchmark_model
    timing = benchmark_model(model, seed, args.device, repetitions=5 if args.engineering else 15)
    peak = int(torch.cuda.max_memory_allocated(args.device)) if str(args.device).startswith("cuda") else None
    result = {**final_meta, "status": "engineering_complete" if args.engineering else "completed",
              "checkpoint_sha256": ck_sha, "evaluation": scores, "replay_exact": True,
              "timing": timing, "peak_allocated_bytes": peak,
              "elapsed_seconds": time.monotonic() - start,
              "qualification": "PENDING_COMPLETE_PAIRED_MATRIX_AND_INDEPENDENT_REVIEW"}
    write_json(folder / "result.json", result)
    print(json.dumps({"fit": identity, "status": result["status"],
                      "near_families": scores["8_test_seen"]["complete_families"],
                      "families": args.eval_families, "elapsed_seconds": result["elapsed_seconds"]}), flush=True)
    return result


def grid(shard_index=0, shard_count=1):
    # Interleave model families within each seed/supervision condition.
    jobs = [(family, fraction, seed) for seed in SEEDS for fraction in FRACTIONS for family in FAMILIES]
    random.Random(21036).shuffle(jobs)
    return jobs[shard_index::shard_count]


def calibrate(args):
    if not str(args.device).startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError("GPU budget calibration requires an actual CUDA device")
    families = {}
    for family in FAMILIES:
        configure(2100001, args.device)
        model = model_for(family, 2100001, args.device)
        reference = model_for(family, 2100001, "cpu")
        reference.load_state_dict({key: value.detach().cpu() for key, value in model.state_dict().items()})
        cpu_batch = make_batch(2100001, 10000, 8, 8, "train", 1.0)
        gpu_batch = cpu_batch.to(args.device)
        cpu_out = reference(cpu_batch.k, cpu_batch.v, cpu_batch.tokens)
        gpu_out = model(gpu_batch.k, gpu_batch.v, gpu_batch.tokens)
        output_error = max(float((gpu_out[key].detach().cpu() - cpu_out[key].detach()).abs().max())
                           for key in ("values", "aggregate", "support"))
        for key in ("values", "aggregate", "support"):
            torch.testing.assert_close(gpu_out[key].detach().cpu(), cpu_out[key].detach(), rtol=1e-4, atol=2e-5)
        cpu_loss, _ = loss_for(reference, cpu_batch)
        gpu_loss, _ = loss_for(model, gpu_batch)
        cpu_loss.backward()
        gpu_loss.backward()
        gradient_error = 0.0
        for (_, left), (_, right) in zip(reference.named_parameters(), model.named_parameters()):
            if left.grad is None or right.grad is None:
                raise AssertionError("A trainable parameter has no parity-check gradient")
            gradient_error = max(gradient_error, float((left.grad - right.grad.cpu()).abs().max()))
            torch.testing.assert_close(right.grad.cpu(), left.grad, rtol=3e-4, atol=5e-5)
        with torch.no_grad():
            prefix = model.encode_prefix(gpu_batch.k[:, :3], gpu_batch.v[:, :3])
            prefix = model.encode_prefix(gpu_batch.k[:, 3:], gpu_batch.v[:, 3:], prefix)
            cached = model.answer(prefix, gpu_batch.tokens)
            for key in ("values", "aggregate"):
                torch.testing.assert_close(cached[key], gpu_out[key], rtol=1e-5, atol=2e-6)
        del reference, cpu_out, gpu_out
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
        for step in range(8):
            update(model, optimizer, make_batch(2100001, step, args.batch_size, 8, "train", 1.0).to(args.device))
        torch.cuda.reset_peak_memory_stats(args.device)
        sync(args.device)
        start = time.perf_counter()
        for step in range(8, 32):
            update(model, optimizer, make_batch(2100001, step, args.batch_size, 8, "train", 1.0).to(args.device))
        sync(args.device)
        seconds = (time.perf_counter() - start) / 24
        # Measure the actual complete evaluation/replay/profile/checkpoint work
        # at full panel shapes; a fixed overhead guess is insufficient.
        overhead_start = time.perf_counter()
        model.eval()
        first_scores = evaluate(model, 2100001, args.device, 256)
        calibration_checkpoint = Path(args.output) / f"calibration_{family}.pt"
        calibration_checkpoint.parent.mkdir(parents=True, exist_ok=True)
        save_checkpoint(calibration_checkpoint, model, optimizer,
                        {"engineering_only": True, "purpose": "GPU budget calibration"})
        restored = model_for(family, 2100001, args.device)
        restored.load_state_dict(torch.load(calibration_checkpoint, map_location=args.device, weights_only=True)["model"])
        second_scores = evaluate(restored, 2100001, args.device, 256)
        if first_scores != second_scores:
            raise AssertionError("CUDA calibration checkpoint replay mismatch")
        from benchmark import benchmark_model
        benchmark_model(model, 2100001, args.device, repetitions=15)
        sync(args.device)
        overhead_seconds = time.perf_counter() - overhead_start
        calibration_checkpoint.unlink()
        del restored, first_scores, second_scores
        families[family] = {"seconds_per_update": seconds, "history_batch_size": args.batch_size,
                            "parameters": parameter_count(model), "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(args.device)),
                            "warmup_updates": 8, "timed_updates": 24,
                            "cpu_cuda_forward_max_abs_error": output_error,
                            "cpu_cuda_gradient_max_abs_error": gradient_error,
                            "streaming_parity": True,
                            "measured_evaluation_replay_profile_checkpoint_seconds": overhead_seconds}
        del model, optimizer
        torch.cuda.empty_cache()
    jobs = grid(args.shard_index, args.shard_count)
    estimated = sum(families[family]["seconds_per_update"] * args.steps for family, _, _ in jobs)
    overhead = sum(families[family]["measured_evaluation_replay_profile_checkpoint_seconds"] for family, _, _ in jobs)
    receipt = {"status": "passed", "engineering_only": True, "device": str(args.device),
               "environment": environment(args.device), "families": families,
               "source": source_manifest(), "shard_index": args.shard_index,
               "shard_count": args.shard_count, "planned_jobs": jobs,
               "planned_fit_count": len(jobs), "training_steps": args.steps,
               "estimated_training_seconds": estimated,
               "estimated_evaluation_replay_profile_checkpoint_seconds": overhead,
               "conservative_required_seconds": (estimated + overhead) * 1.3 + 300,
               "engineering_optimizer_updates": 32 * len(FAMILIES),
               "scientific_fit_count": 0}
    write_json(Path(args.output) / "calibration.json", receipt)
    print(json.dumps(receipt), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--family", choices=FAMILIES, default="cog")
    parser.add_argument("--seed", type=int, default=SEEDS[0])
    parser.add_argument("--label-fraction", type=float, choices=FRACTIONS, default=0.05)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--budget-seconds", type=float, default=4800)
    parser.add_argument("--eval-families", type=int, default=256)
    parser.add_argument("--matrix", action="store_true")
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--engineering", action="store_true")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    args = parser.parse_args()
    if args.steps < 1 or args.batch_size < 1 or args.eval_families < 1 or not np.isfinite(args.budget_seconds) or args.budget_seconds <= 0:
        parser.error("Steps, batches, evaluation size and finite time budget must be positive")
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        parser.error("Invalid shard identity")
    if args.engineering:
        if args.steps > 8 or args.eval_families > 8 or args.matrix:
            parser.error("Engineering mode permits at most 8 updates and 8 families, never a matrix")
    elif not args.calibrate and (args.steps != STEPS or args.batch_size != BATCH_SIZE or args.eval_families != 256):
        parser.error("Scientific recipe is frozen at 2700 updates, batch32, 256 families")
    if not args.engineering and not str(args.device).startswith("cuda"):
        parser.error("Scientific fits require CUDA; CPU is engineering-only")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.calibrate:
        calibrate(args)
        return
    jobs = grid(args.shard_index, args.shard_count) if args.matrix else [(args.family, args.label_fraction, args.seed)]
    write_json(args.output / "RUN_START.json", {"jobs": jobs, "arguments": vars(args) | {"output": str(args.output)},
                                              "source": source_manifest(), "started_unix": time.time()})
    deadline = time.monotonic() + args.budget_seconds
    results = []
    for family, fraction, seed in jobs:
        results.append(run_fit(family, fraction, seed, args, deadline))
    write_json(args.output / "SHARD_COMPLETE.json", {"completed": len(results), "planned": len(jobs),
                                                    "engineering_only": args.engineering,
                                                    "fit_ids": [str(r["family"]) + ":" + str(r["label_fraction"]) + ":" + str(r["seed"]) for r in results]})


if __name__ == "__main__":
    main()
