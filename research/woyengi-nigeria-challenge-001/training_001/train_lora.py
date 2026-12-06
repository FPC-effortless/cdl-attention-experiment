#!/usr/bin/env python3
"""Prospective, single-GPU, one-epoch Qwen3 LoRA qualification recipe.

This file creates no model until explicitly invoked without --validate-only.
Defaults are cache-only. There is no CPU training or remote-code option.
The tiny local tests qualify engineering behavior, not model capability.

APIs checked against primary sources on 2026-12-06:
https://huggingface.co/docs/peft/v0.17.0/en/developer_guides/quantization
https://huggingface.co/docs/peft/v0.17.0/en/package_reference/peft_model
https://pypi.org/project/peft/0.17.1/
https://huggingface.co/docs/transformers/v4.57.3/en/model_doc/qwen3
https://docs.pytorch.org/docs/2.10/notes/amp_examples.html
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import signal
import subprocess
import sys
import time
import unicodedata


MODEL = "Qwen/Qwen3-1.7B"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
SOURCE = {"repo_id": "CohereLabs/aya_dataset",
          "revision": "f9ea04583f02a8f86404ff6c58bf75fe637df8a2",
          "split": "train", "annotation_type": "original-annotations"}
LANGUAGES = {"eng", "hau", "ibo", "yor"}
PACKAGES = {"transformers": "4.57.3", "peft": "0.17.1", "accelerate": "1.12.0",
            "bitsandbytes": "0.48.2", "safetensors": "0.7.0",
            "huggingface-hub": "0.36.0", "tokenizers": "0.22.1"}
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
MASK_VERSION = "qwen3_exact_template_prefix_assistant_plus_eos_v1"
SEED = 20261206


def canonical(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                       allow_nan=False) + "\n").encode("utf-8")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def unique_keys(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"Duplicate JSON key: {key}")
        value[key] = item
    return value


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique_keys)


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        handle.write(canonical(value))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def normalized(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


@dataclass(frozen=True)
class Limits:
    max_sequence_tokens: int = 512
    max_optimizer_steps: int = 200
    max_wall_seconds: int = 2700
    accumulation_examples: int = 16
    checkpoint_steps: int = 20
    save_reserve_seconds: int = 60

    def validate(self):
        caps = {"max_sequence_tokens": 512, "max_optimizer_steps": 200,
                "max_wall_seconds": 2700, "accumulation_examples": 16,
                "checkpoint_steps": 20, "save_reserve_seconds": 60}
        for name, cap in caps.items():
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or not 0 < value <= cap:
                raise ValueError(f"{name} must be an integer in [1, {cap}]")
        if self.max_wall_seconds <= self.save_reserve_seconds:
            raise ValueError("Wall budget must exceed checkpoint save reserve")


def read_data_pack(manifest_path, expected_hash):
    manifest_path = Path(manifest_path).resolve()
    if not re.fullmatch(r"[0-9a-f]{64}", expected_hash) or file_sha(manifest_path) != expected_hash:
        raise ValueError("Manifest SHA256 mismatch or invalid expected hash")
    manifest = read_json(manifest_path)
    if any(manifest.get("source", {}).get(key) != value for key, value in SOURCE.items()):
        raise ValueError("Only the pinned original-human Aya train source is allowed")
    splits, seen_ids, seen_pairs = {}, set(), set()
    for split in ("train", "dev"):
        spec = manifest["files"][split]
        relative = Path(spec["path"])
        path = manifest_path.parent / relative
        if relative.is_absolute() or len(relative.parts) != 1 or path.is_symlink() or not path.is_file():
            raise ValueError("Data files must be ordinary files beside the manifest")
        if not re.fullmatch(r"[0-9a-f]{64}", spec["sha256"]) or file_sha(path) != spec["sha256"]:
            raise ValueError(f"{split} data SHA256 mismatch")
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line, object_pairs_hook=unique_keys)
            if not isinstance(row, dict):
                raise ValueError("Expected a row object")
            for key in ("id", "language", "source_group_id", "prompt", "target"):
                if not isinstance(row.get(key), str) or not row[key].strip():
                    raise ValueError(f"Missing/nonempty string required: {key}")
            if row["language"] not in LANGUAGES or row["id"] in seen_ids:
                raise ValueError("Unapproved language or duplicate row ID")
            pair = (normalized(row["prompt"]), normalized(row["target"]))
            if pair in seen_pairs:
                raise ValueError("Duplicate normalized prompt/target pair in data pack")
            seen_ids.add(row["id"])
            seen_pairs.add(pair)
            rows.append(row)
        if isinstance(spec["rows"], bool) or len(rows) != spec["rows"] or not rows:
            raise ValueError(f"{split} declared row count mismatch or empty split")
        if {row["language"] for row in rows} != LANGUAGES:
            raise ValueError(f"{split} must contain all four approved languages")
        splits[split] = rows
    for key, transform in (("source_group_id", lambda x: x), ("prompt", normalized)):
        left = {transform(row[key]) for row in splits["train"]}
        right = {transform(row[key]) for row in splits["dev"]}
        if left & right:
            raise ValueError(f"Train/dev overlap in {key}")
    counts = Counter(row["language"] for rows in splits.values() for row in rows)
    if any(count > 600 for count in counts.values()):
        raise ValueError("At most 600 selected rows per language, including dev, are allowed")
    return manifest, splits


def encode_assistant(tokenizer, row, max_tokens):
    """Reject alteration/truncation; mask verified prompt IDs, supervise answer+EOS.

    The fixed Qwen template strips initial newlines from assistant content and
    treats thinking markers specially. Such source strings are rejected, never
    silently transformed. The final template newline after EOS is not trained.
    """
    for token in set(tokenizer.all_special_tokens) | {"<think>", "</think>"}:
        if token and (token in row["prompt"] or token in row["target"]):
            raise ValueError("source_contains_control_token")
    user = [{"role": "user", "content": row["prompt"]}]
    prefix = tokenizer.apply_chat_template(user, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False)
    whole = tokenizer.apply_chat_template(user + [{"role": "assistant", "content": row["target"]}],
                                           tokenize=False, add_generation_prompt=False, enable_thinking=False)
    eos = tokenizer.eos_token
    if not eos or whole != prefix + row["target"] + eos + "\n":
        raise ValueError("template_altered_target_or_assistant_boundary")
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    ids = tokenizer.encode(whole[:-1], add_special_tokens=False)
    if not prefix_ids or ids[:len(prefix_ids)] != prefix_ids:
        raise ValueError("tokenized_assistant_prefix_mismatch")
    suffix = ids[len(prefix_ids):]
    if len(suffix) < 2 or suffix[-1] != tokenizer.eos_token_id or tokenizer.eos_token_id in suffix[:-1]:
        raise ValueError("missing_answer_or_ambiguous_eos")
    if len(ids) > max_tokens:
        raise ValueError("overlength_no_truncation")
    labels = [-100] * len(prefix_ids) + suffix
    return {"id": row["id"], "language": row["language"], "source_group_id": row["source_group_id"],
            "input_ids": ids, "labels": labels, "prompt_tokens": len(prefix_ids),
            "supervised_tokens": len(suffix), "target_sha256": sha(row["target"].encode("utf-8"))}


def tokenize_pack(tokenizer, splits, limits, output):
    tokenized, audit = {}, {"mask_version": MASK_VERSION, "truncation": False, "splits": {}}
    for split, rows in splits.items():
        accepted, rejected = [], []
        for row in rows:
            try:
                accepted.append(encode_assistant(tokenizer, row, limits.max_sequence_tokens))
            except ValueError as error:
                rejected.append({"id": row["id"], "language": row["language"], "reason": str(error)})
        target = output / f"tokenized_{split}.jsonl"
        with target.open("xb") as handle:
            for entry in accepted:
                handle.write(canonical(entry))
        audit["splits"][split] = {"source_rows": len(rows), "accepted_rows": len(accepted),
                                  "by_language": dict(Counter(row["language"] for row in accepted)),
                                  "input_tokens": sum(len(row["input_ids"]) for row in accepted),
                                  "supervised_tokens": sum(row["supervised_tokens"] for row in accepted),
                                  "rejected": rejected, "tokens_sha256": file_sha(target)}
        tokenized[split] = accepted
    atomic_json(output / "tokenization_audit.json", audit)
    if any({row["language"] for row in rows} != LANGUAGES for rows in tokenized.values()):
        raise ValueError("Tokenization left a train/dev language empty; inspect rejection audit")
    return tokenized, sha(canonical(audit))


def capture_rng(torch):
    return {"python": random.getstate(), "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(torch, state):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"]:
        if not torch.cuda.is_available() or len(state["torch_cuda"]) != torch.cuda.device_count():
            raise ValueError("CUDA RNG device count differs from checkpoint")
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def training_state(torch, optimizer, scheduler, scaler, progress):
    return {"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(), "rng": capture_rng(torch), "progress": dict(progress)}


def restore_training_state(torch, state, optimizer, scheduler, scaler):
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])
    restore_rng(torch, state["rng"])
    return dict(state["progress"])


def check_identity(metadata, expected):
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"Checkpoint identity mismatch: {key}")


def inspect_checkpoint(path, expected=None):
    path = Path(path).resolve()
    manifest = read_json(path / "checkpoint_manifest.json")
    files = manifest.get("files", {})
    required = {"metadata.json", "training_state.pt", "adapter/adapter_config.json",
                "adapter/adapter_model.safetensors"}
    if not required <= set(files):
        raise ValueError("Incomplete checkpoint")
    for name, digest in files.items():
        relative = Path(name)
        target = path / relative
        if relative.is_absolute() or ".." in relative.parts or target.is_symlink() or not target.is_file():
            raise ValueError("Unsafe checkpoint file path")
        if file_sha(target) != digest:
            raise ValueError(f"Checkpoint file SHA256 mismatch: {name}")
    metadata = read_json(path / "metadata.json")
    if expected:
        check_identity(metadata, expected)
    return metadata


def save_checkpoint(torch, output, model, optimizer, scheduler, scaler, progress, identity):
    """Only called with zero pending gradients, after a complete optimizer update."""
    destination = output / "checkpoints" / f"step-{progress['optimizer_steps']:06d}"
    if destination.exists():
        inspect_checkpoint(destination, identity)
        return destination
    destination.parent.mkdir(exist_ok=True)
    staging = destination.with_name(destination.name + ".incomplete")
    staging.mkdir(exist_ok=False)
    model.save_pretrained(staging / "adapter", safe_serialization=True)
    torch.save(training_state(torch, optimizer, scheduler, scaler, progress), staging / "training_state.pt")
    atomic_json(staging / "metadata.json", {**identity, "progress": dict(progress),
                                           "pending_gradient_microbatches": 0})
    files = {str(p.relative_to(staging)): file_sha(p) for p in sorted(staging.rglob("*")) if p.is_file()}
    atomic_json(staging / "checkpoint_manifest.json", {"schema": "woyengi-lora-checkpoint-v1", "files": files})
    for path in staging.rglob("*"):
        if path.is_file():
            with path.open("rb") as handle:
                os.fsync(handle.fileno())
    os.replace(staging, destination)
    atomic_json(output / "latest_checkpoint.json", {"path": str(destination.relative_to(output)),
                                                   "manifest_sha256": file_sha(destination / "checkpoint_manifest.json")})
    return destination


class BudgetStop(Exception):
    pass


class WorkJournal:
    """Durable observed work, including work discarded before an optimizer step.

    A killed process can execute work before its next durable event, so these
    counters are lower bounds. 'Started' tokens describe the scheduled row;
    completed-forward/backward tokens record completion of those operations.
    """
    def __init__(self, output):
        self.output = output
        self.path = output / "attempts.jsonl"
        self.path.open("x").close()
        self.counts = Counter()
        self.group = None
        self.incomplete_groups = []

    def persist(self, event):
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(canonical(event).decode())
            handle.flush()
            os.fsync(handle.fileno())
        atomic_json(self.output / "work_accounting.json", {
            "counts": dict(self.counts), "current_group": self.group,
            "incomplete_groups": self.incomplete_groups, "counts_are_lower_bounds": True,
            "meaning": "Observed work in this launch, including discarded attempts; started token counts are scheduled tokens, and forced kills can leave unrecorded work"})

    def begin_group(self, step, rows):
        self.group = {"intended_optimizer_step": step, "row_ids": [r["id"] for r in rows],
                      "counts": {}, "status": "in_progress"}
        self.persist({"event": "group_started", **self.group})

    def __call__(self, stage, row):
        increments = {f"{stage}_rows": 1, f"{stage}_input_tokens": len(row["input_ids"]),
                      f"{stage}_supervised_tokens": row["supervised_tokens"]}
        self.counts.update(increments)
        group_counts = Counter(self.group["counts"])
        group_counts.update(increments)
        self.group["counts"] = dict(group_counts)
        self.persist({"event": stage, "row_id": row["id"], "language": row["language"],
                      "intended_optimizer_step": self.group["intended_optimizer_step"], **increments})

    def finish_group(self, status, reason=None):
        self.group.update(status=status, reason=reason)
        if status == "incomplete_discarded":
            self.incomplete_groups.append(dict(self.group))
        elif status == "optimizer_committed":
            self.counts["optimizer_committed_rows_this_launch"] += len(self.group["row_ids"])
        event = {"event": "group_finished", **self.group}
        self.group = None
        self.persist(event)


def optimizer_group(torch, model, rows, optimizer, scheduler, scaler, device, deadline,
                    reserve_seconds, use_amp=True, attempt_callback=None):
    """One update, token-weighted across the whole group, including a short last group.

    On a cooperative budget stop, gradients and RNG are rolled back to the last
    optimizer boundary. Overflow/nonfinite loss aborts rather than being hidden.
    """
    group_tokens = sum(row["supervised_tokens"] for row in rows)
    if not rows or group_tokens <= 0:
        raise ValueError("Empty optimizer group")
    initial_rng = capture_rng(torch)
    optimizer.zero_grad(set_to_none=True)
    nll = 0.0
    try:
        for row in rows:
            if time.monotonic() + reserve_seconds >= deadline:
                raise BudgetStop("walltime_budget_before_optimizer_boundary")
            if attempt_callback:
                attempt_callback("started", row)
            ids = torch.tensor([row["input_ids"]], dtype=torch.long, device=device)
            labels = torch.tensor([row["labels"]], dtype=torch.long, device=device)
            amp = torch.autocast(device_type="cuda", dtype=torch.float16) if use_amp else nullcontext()
            with amp:
                loss = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels, use_cache=False).loss
            loss_value = float(loss.detach().item())
            if attempt_callback:
                attempt_callback("completed_forward", row)
            if not bool(torch.isfinite(loss).item()):
                raise FloatingPointError("Nonfinite assistant-only loss")
            count = row["supervised_tokens"]
            nll += loss_value * count
            scaler.scale(loss * (count / group_tokens)).backward()
            if attempt_callback:
                if use_amp:
                    torch.cuda.synchronize(device)
                attempt_callback("completed_backward", row)
        if time.monotonic() + reserve_seconds >= deadline:
            raise BudgetStop("walltime_budget_before_optimizer_boundary")
        scaler.unscale_(optimizer)
        parameters = [p for p in model.parameters() if p.requires_grad]
        grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        learning_rate = optimizer.param_groups[0]["lr"]
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        if any(not bool(torch.isfinite(p).all().item()) for p in parameters):
            raise FloatingPointError("Nonfinite adapter parameters after optimizer update")
        optimizer.zero_grad(set_to_none=True)
        return {"supervised_tokens": group_tokens, "negative_log_likelihood_sum": nll,
                "assistant_token_loss": nll / group_tokens, "learning_rate": learning_rate,
                "gradient_norm_before_clip": float(grad_norm.item())}
    except BudgetStop:
        optimizer.zero_grad(set_to_none=True)
        restore_rng(torch, initial_rng)
        raise


def runtime_environment(torch, device):
    actual = {name: importlib.metadata.version(name) for name in PACKAGES}
    if actual != PACKAGES:
        raise ValueError(f"Dependency pins differ: expected {PACKAGES}; actual {actual}")
    properties = torch.cuda.get_device_properties(device)
    return {"python": platform.python_version(), "packages": actual, "torch": torch.__version__,
            "torch_cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "selected_cuda_device": str(device), "selected_cuda_index": device.index,
            "gpu_name": properties.name, "gpu_capability": list(torch.cuda.get_device_capability(device)),
            "gpu_count": torch.cuda.device_count(), "gpu_total_memory_bytes": properties.total_memory,
            "deterministic_algorithms_requested": True, "tf32": False,
            "qualification": "GPU numerical replay and throughput have not been qualified by local fixture tests"}


def run_worker(config):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    if not config["allow_download"]:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    started = time.monotonic()
    deadline = started + config["remaining_wall_seconds"]
    output = Path(config["output_dir"])
    recipe = config["recipe"]
    limits = Limits(**recipe["limits"])
    limits.validate()
    if config["recipe_sha256"] != sha(canonical(recipe)) or recipe["runner_sha256"] != file_sha(__file__):
        raise ValueError("Worker recipe or runner hash mismatch")
    if not 0 < config["remaining_wall_seconds"] <= limits.max_wall_seconds:
        raise ValueError("Invalid remaining walltime budget")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; this recipe has no real-model CPU training fallback")
    torch.cuda.set_device(config["device"])
    device = torch.device(config["device"])
    environment = runtime_environment(torch, device)
    atomic_json(output / "runtime.json", environment)
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_cosine_schedule_with_warmup
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    manifest, splits = read_data_pack(config["manifest"], recipe["manifest_sha256"])
    if recipe != build_recipe(manifest, recipe["manifest_sha256"], limits):
        raise ValueError("Worker configuration is outside the fixed prospective recipe")
    loading = {"revision": REVISION, "trust_remote_code": False,
               "local_files_only": not config["allow_download"], "cache_dir": config["cache_dir"]}
    tokenizer = AutoTokenizer.from_pretrained(MODEL, **loading)
    if not isinstance(tokenizer.chat_template, str) or "enable_thinking" not in tokenizer.chat_template:
        raise ValueError("Pinned tokenizer must expose the Qwen thinking-disable template setting")
    tokenized, audit_hash = tokenize_pack(tokenizer, splits, limits, output)
    order = list(range(len(tokenized["train"])))
    random.Random(SEED).shuffle(order)
    order_ids = [tokenized["train"][index]["id"] for index in order]
    atomic_json(output / "training_order.json", {"seed": SEED, "epochs": 1, "ids": order_ids})
    order_hash = sha(canonical(order_ids))
    expected_identity = {"recipe_sha256": config["recipe_sha256"], "tokenization_sha256": audit_hash,
                         "order_sha256": order_hash, "environment_sha256": sha(canonical(environment)),
                         "model": MODEL, "revision": REVISION, "mask_version": MASK_VERSION,
                         "selected_cuda_device": str(device)}
    resume = Path(config["resume"]) if config["resume"] else None
    metadata = inspect_checkpoint(resume, expected_identity) if resume else None
    if time.monotonic() + limits.save_reserve_seconds >= deadline:
        raise BudgetStop("walltime_budget_during_tokenization")
    quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                     bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    base = AutoModelForCausalLM.from_pretrained(MODEL, **loading, use_safetensors=True,
                                              device_map={"": str(device)}, dtype=torch.float16,
                                              quantization_config=quantization, attn_implementation="eager")
    if getattr(base.config, "_commit_hash", None) != REVISION:
        raise ValueError("Loaded base-model config revision is missing or differs from the immutable pin")
    base.config.use_cache = False
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True,
                                           gradient_checkpointing_kwargs={"use_reentrant": False})
    adapter_config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=TARGET_MODULES,
                                bias="none", task_type="CAUSAL_LM", base_model_name_or_path=MODEL,
                                revision=REVISION)
    model = (PeftModel.from_pretrained(base, str(resume / "adapter"), is_trainable=True,
                                      autocast_adapter_dtype=True, local_files_only=True)
             if resume else get_peft_model(base, adapter_config, autocast_adapter_dtype=True))
    actual_adapter = model.peft_config["default"].to_dict()
    for key in ("r", "lora_alpha", "lora_dropout", "bias", "task_type", "revision"):
        if actual_adapter.get(key) != adapter_config.to_dict()[key]:
            raise ValueError(f"Adapter configuration mismatch: {key}")
    if set(actual_adapter["target_modules"]) != set(TARGET_MODULES):
        raise ValueError("Adapter target module mismatch")
    if any(p.requires_grad and "lora_" not in name for name, p in model.named_parameters()):
        raise ValueError("Unexpected trainable base parameter")
    trainable, total = model.get_nb_trainable_parameters()
    if trainable <= 0 or trainable >= total:
        raise ValueError("Invalid adapter trainable parameter count")
    atomic_json(output / "model_info.json", {"model": MODEL, "revision": REVISION,
                  "config_commit_hash": base.config._commit_hash, "actual_total_parameters": total,
                  "actual_trainable_parameters": trainable, "quantization": "nf4_double_quant",
                  "compute_dtype": "float16", "adapter_dtype_autocast": "float32 where supported by PEFT",
                  "memory_footprint_bytes": model.get_memory_footprint(), "device": str(device),
                  "gradient_checkpointing": True, "attention": "eager", "chat_template_sha256": sha(tokenizer.chat_template.encode())})
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4,
                                 betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, foreach=False)
    planned_steps = min(limits.max_optimizer_steps, math.ceil(len(order) / limits.accumulation_examples))
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=max(1, math.ceil(0.03 * planned_steps)),
                                               num_training_steps=planned_steps)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)
    progress = {"optimizer_steps": 0, "next_example": 0, "committed_input_tokens": 0,
                "committed_supervised_tokens": 0, "committed_rows_by_language": {},
                "planned_optimizer_steps": planned_steps, "accepted_train_rows": len(order)}
    if resume:
        state = torch.load(resume / "training_state.pt", map_location="cpu", weights_only=True)
        if state["progress"] != metadata["progress"] or metadata["pending_gradient_microbatches"] != 0:
            raise ValueError("Checkpoint progress mismatch or non-boundary checkpoint")
        progress = restore_training_state(torch, state, optimizer, scheduler, scaler)
        cursor = progress["next_example"]
        if not (0 <= cursor <= len(order)) or (cursor != len(order) and cursor % limits.accumulation_examples):
            raise ValueError("Invalid resumed sample cursor")
        if progress["optimizer_steps"] != math.ceil(cursor / limits.accumulation_examples):
            raise ValueError("Optimizer step/cursor mismatch")
        if progress["planned_optimizer_steps"] != planned_steps or progress["accepted_train_rows"] != len(order):
            raise ValueError("Resume schedule/data size mismatch")
    model.train()
    torch.cuda.reset_peak_memory_stats(device)
    checkpoint = save_checkpoint(torch, output, model, optimizer, scheduler, scaler, progress, expected_identity)
    reason = "single_epoch_exhausted"
    journal = WorkJournal(output)
    with (output / "optimizer_steps.jsonl").open("x", encoding="utf-8") as log:
        while progress["next_example"] < len(order):
            if progress["optimizer_steps"] >= limits.max_optimizer_steps:
                reason = "optimizer_step_budget"
                break
            start = progress["next_example"]
            group = [tokenized["train"][index] for index in order[start:start + limits.accumulation_examples]]
            step_started = time.monotonic()
            journal.begin_group(progress["optimizer_steps"] + 1, group)
            try:
                measured = optimizer_group(torch, model, group, optimizer, scheduler, scaler, device,
                                            deadline, limits.save_reserve_seconds, attempt_callback=journal)
            except BudgetStop as error:
                reason = str(error)
                journal.finish_group("incomplete_discarded", reason)
                break
            except BaseException as error:
                journal.finish_group("incomplete_discarded", f"{type(error).__name__}: {error}")
                raise
            journal.finish_group("optimizer_committed")
            progress["optimizer_steps"] += 1
            progress["next_example"] += len(group)
            progress["committed_input_tokens"] += sum(len(row["input_ids"]) for row in group)
            progress["committed_supervised_tokens"] += measured["supervised_tokens"]
            counts = Counter(progress["committed_rows_by_language"])
            counts.update(row["language"] for row in group)
            progress["committed_rows_by_language"] = dict(counts)
            entry = {**measured, **progress, "row_ids": [row["id"] for row in group],
                     "optimizer_group_seconds": time.monotonic() - step_started,
                     "worker_elapsed_seconds": time.monotonic() - started,
                     "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device)}
            log.write(canonical(entry).decode())
            log.flush()
            os.fsync(log.fileno())
            atomic_json(output / "progress.json", entry)
            if progress["optimizer_steps"] % limits.checkpoint_steps == 0:
                checkpoint = save_checkpoint(torch, output, model, optimizer, scheduler, scaler, progress, expected_identity)
    checkpoint = save_checkpoint(torch, output, model, optimizer, scheduler, scaler, progress, expected_identity)
    complete = progress["next_example"] == len(order)
    result = {"status": "completed_single_epoch" if complete else "incomplete_budget", "stop_reason": reason,
              "training_performed": progress["optimizer_steps"] > 0, "progress": progress,
              "final_checkpoint": str(checkpoint.relative_to(output)), "recipe_sha256": config["recipe_sha256"],
              "dev_used_for_gradients": False, "dev_scored": False,
              "worker_elapsed_seconds": time.monotonic() - started,
              "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
              "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
              "observed_work_counts_this_launch": dict(journal.counts), "work_counts_are_lower_bounds": True,
              "interpretation": "Prospective qualification run; training loss is not capability evidence. The committed schedule has one epoch; failed groups and checkpoint recovery can repeat actual exposure."}
    atomic_json(output / "result.json", result)
    print(json.dumps(result), flush=True)


def build_recipe(manifest, manifest_hash, limits):
    limits.validate()
    return {"schema": "woyengi-lora-recipe-v1", "model": MODEL, "revision": REVISION,
            "tokenizer_revision": REVISION, "source": SOURCE, "manifest_sha256": manifest_hash,
            "data_sha256": {split: manifest["files"][split]["sha256"] for split in ("train", "dev")},
            "runner_sha256": file_sha(__file__), "packages": PACKAGES, "limits": asdict(limits),
            "epochs": 1, "seed": SEED, "microbatch_examples": 1, "quantization": "nf4_double_quant",
            "compute_dtype": "float16", "learning_rate": 2e-4, "weight_decay": 0.01,
            "scheduler": "cosine", "warmup_fraction": 0.03, "gradient_clip": 1.0,
            "lora": {"rank": 16, "alpha": 32, "dropout": 0.05, "target_modules": TARGET_MODULES},
            "mask_version": MASK_VERSION, "thinking_enabled": False,
            "loss_reduction": "assistant_plus_eos_token_mean_over_entire_accumulation_group",
            "overlength": "reject_and_report_without_truncation", "dev_use": "integrity_and_tokenization_only"}


class SupervisorTerminated(Exception):
    pass


def stop_worker(process, grace_seconds):
    """Terminate our own process group and reap its leader; tolerate exit races."""
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            return process.wait(timeout=max(0.0, grace_seconds))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    return process.wait()


def supervise(command, stdout, stderr, max_wall_seconds):
    """Always clean up the isolated worker, including SIGTERM and other failures."""
    process, problem, reason = None, None, "worker_exited"
    started = time.monotonic()
    previous_term = signal.getsignal(signal.SIGTERM)
    previous_int = signal.getsignal(signal.SIGINT)
    def on_term(signum, frame):
        raise SupervisorTerminated("Supervisor received SIGTERM")
    signal.signal(signal.SIGTERM, on_term)
    try:
        process = subprocess.Popen(command, stdout=stdout, stderr=stderr, start_new_session=True)
        process.wait(timeout=max(0.0, max_wall_seconds - 2.0))
    except subprocess.TimeoutExpired:
        reason = "hard_walltime_budget"
    except KeyboardInterrupt:
        reason = "interrupted"
    except SupervisorTerminated:
        reason = "supervisor_sigterm"
    except BaseException as error:
        reason, problem = "supervisor_error", f"{type(error).__name__}: {error}"
    finally:
        # A repeated termination signal must not interrupt the short cleanup.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            returncode = stop_worker(process, min(2.0, max_wall_seconds - (time.monotonic() - started))) if process else None
        finally:
            signal.signal(signal.SIGTERM, previous_term)
            signal.signal(signal.SIGINT, previous_int)
    return {"worker_returncode": returncode, "stop_reason": reason, "supervisor_error": problem,
            "worker_pid": process.pid if process else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--max-sequence-tokens", type=int, default=512)
    parser.add_argument("--max-optimizer-steps", type=int, default=200)
    parser.add_argument("--max-wall-seconds", type=int, default=2700)
    parser.add_argument("--_worker-config", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args._worker_config:
        config = read_json(args._worker_config)
        try:
            run_worker(config)
        except BaseException as error:
            atomic_json(Path(config["output_dir"]) / "worker_error.json",
                        {"error_type": type(error).__name__, "error": str(error), "complete": False})
            raise
        return
    if not args.manifest or not args.manifest_sha256:
        parser.error("--manifest and --manifest-sha256 are required")
    manifest, splits = read_data_pack(args.manifest, args.manifest_sha256)
    limits = Limits(max_sequence_tokens=args.max_sequence_tokens, max_optimizer_steps=args.max_optimizer_steps,
                    max_wall_seconds=args.max_wall_seconds)
    recipe = build_recipe(manifest, args.manifest_sha256, limits)
    recipe_hash = sha(canonical(recipe))
    if args.validate_only:
        print(json.dumps({"data_pack_valid": True, "training_performed": False,
                          "recipe_sha256": recipe_hash,
                          "rows": {split: len(rows) for split, rows in splits.items()}}, indent=2))
        return
    if not re.fullmatch(r"cuda:\d+", args.device):
        raise ValueError("An explicit CUDA device is required; CPU training is not supported")
    if not args.output or args.output.exists():
        raise ValueError("A new, nonexistent --output directory is required")
    output = args.output.resolve()
    if output == args.manifest.resolve().parent or args.manifest.resolve().parent in output.parents:
        raise ValueError("Outputs cannot be written inside the source data directory")
    prior_elapsed, prior_work_counts, replay_rows_lower_bound = 0.0, {}, 0
    if args.resume:
        metadata = inspect_checkpoint(args.resume, {"recipe_sha256": recipe_hash, "model": MODEL,
                                                   "revision": REVISION, "selected_cuda_device": args.device})
        resume_root = args.resume.resolve().parent.parent
        receipt = read_json(resume_root / "run_receipt.json")
        if receipt.get("state") != "terminal" or receipt.get("recipe_sha256") != recipe_hash:
            raise ValueError("Resume requires the original terminal run receipt with matching recipe")
        prior_elapsed = receipt["cumulative_wall_seconds"]
        prior_work_counts = receipt.get("observed_work_counts_cumulative", {})
        previous_progress_path = resume_root / "progress.json"
        if previous_progress_path.is_file():
            previous_progress = read_json(previous_progress_path)
            replay_rows_lower_bound = max(0, previous_progress["next_example"] - metadata["progress"]["next_example"])
        if not isinstance(prior_elapsed, (int, float)) or not math.isfinite(prior_elapsed) or prior_elapsed < 0:
            raise ValueError("Invalid cumulative walltime in resume receipt")
    remaining = limits.max_wall_seconds - prior_elapsed
    if remaining <= limits.save_reserve_seconds:
        raise ValueError("No remaining cumulative walltime; this recipe cannot extend its own budget")
    output.mkdir(parents=True, exist_ok=False)
    config = {"recipe": recipe, "recipe_sha256": recipe_hash, "manifest": str(args.manifest.resolve()),
              "output_dir": str(output), "resume": str(args.resume.resolve()) if args.resume else None,
              "cache_dir": str(args.cache_dir.resolve()) if args.cache_dir else None,
              "device": args.device, "allow_download": args.allow_download,
              "remaining_wall_seconds": remaining, "prior_elapsed_seconds": prior_elapsed,
              "prior_observed_work_counts": prior_work_counts,
              "previously_committed_rows_outside_resumed_checkpoint_lower_bound": replay_rows_lower_bound}
    atomic_json(output / "run_config.json", config)
    atomic_json(output / "run_receipt.json", {"state": "running", "recipe_sha256": recipe_hash,
                                             "prior_elapsed_seconds": prior_elapsed})
    started = time.monotonic()
    with (output / "worker_stdout.log").open("x") as stdout, (output / "worker_stderr.log").open("x") as stderr:
        supervision = supervise([sys.executable, str(Path(__file__).resolve()), "--_worker-config",
                                 str(output / "run_config.json")], stdout, stderr, remaining)
    elapsed = time.monotonic() - started
    work_path = output / "work_accounting.json"
    work = read_json(work_path) if work_path.is_file() else {"counts": {}, "current_group": None, "incomplete_groups": []}
    cumulative_work = Counter(prior_work_counts)
    cumulative_work.update(work["counts"])
    receipt = {"state": "terminal", "recipe_sha256": recipe_hash, **supervision, "launch_wall_seconds": elapsed,
               "cumulative_wall_seconds": prior_elapsed + elapsed,
               "resume_from": config["resume"], "result_available": (output / "result.json").is_file(),
               "observed_work_counts_this_launch": work["counts"],
               "observed_work_counts_cumulative": dict(cumulative_work), "work_counts_are_lower_bounds": True,
               "incomplete_groups": work["incomplete_groups"], "unresolved_group_at_exit": work["current_group"],
               "previously_committed_rows_outside_resumed_checkpoint_lower_bound": replay_rows_lower_bound,
               "note": "Resume retains RNG/optimizer boundary and observed launch time. Counters include discarded attempts; forced kills can lose final events. Recovery may repeat work even though the committed sample schedule is one epoch."}
    atomic_json(output / "run_receipt.json", receipt)
    print(json.dumps(receipt, indent=2))
    if supervision["worker_returncode"] != 0 or supervision["stop_reason"] != "worker_exited":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
