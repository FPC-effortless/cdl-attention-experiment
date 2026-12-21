"""Small, real-data WTAP pilot on the repository's Native COG HH/U models.

This is a research pilot, not a WD-1/FACPA result or a Veritas scientific promotion.
Only feed-forward (static) matrices are ternarized. Recurrent carried state remains FP32.
The WTAP accumulator is dense FP32 evidence (not the low-rank TTF accumulator).
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import platform
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
TRAIN_ADAPTER = REPO / "woyengi-train-001"
import sys
sys.path.insert(0, str(TRAIN_ADAPTER))
from models import build, logits  # noqa: E402

DATA_URL = "https://s3.amazonaws.com/research.metamind.io/wikitext/wikitext-2-raw-v1.zip"
DATA_NAME = "wikitext-2-raw"
SEEDS = (9001, 9011)
ARCHITECTURES = ("HH", "U")
METHODS = ("fp32", "ternary_ste", "wtap_hold", "wtap_project")
STEPS = 256
BATCH = 8
CONTEXT = 128
EVAL_WINDOWS = 96
PEAK_LR = 3e-4
BETA2 = 0.95
THETA = 16.0
TAU = 128.0
CLIP_NORM = 1.0
DEVICE = torch.device("cpu")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_data(data_dir: Path) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    data_dir.mkdir(parents=True, exist_ok=True)
    archive = data_dir / "wikitext-2-raw-v1.zip"
    root = data_dir / DATA_NAME
    if not (root / "wiki.train.raw").exists() or not (root / "wiki.valid.raw").exists():
        if not archive.exists():
            urllib.request.urlretrieve(DATA_URL, archive)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(data_dir)
    train_path = root / "wiki.train.raw"
    valid_path = root / "wiki.valid.raw"
    train = np.frombuffer(train_path.read_bytes(), dtype=np.uint8).copy()
    valid = np.frombuffer(valid_path.read_bytes(), dtype=np.uint8).copy()
    if len(train) <= CONTEXT + 2 or len(valid) <= CONTEXT + 2:
        raise RuntimeError("WikiText-2 files are unexpectedly short")
    meta = {
        "dataset": "WikiText-2 raw v1",
        "source_url": DATA_URL,
        "train_sha256": sha256(train_path),
        "validation_sha256": sha256(valid_path),
        "train_bytes": int(len(train)),
        "validation_bytes": int(len(valid)),
        "tokenization": "UTF-8 bytes; vocabulary 256; no learned tokenizer",
        "test_split_used": False,
    }
    return train, valid, meta


class TernarySTELinear(nn.Module):
    """Ternary forward pass with a full-precision latent master matrix and ordinary autograd."""

    def __init__(self, source: nn.Linear):
        super().__init__()
        self.weight = nn.Parameter(source.weight.detach().clone())
        self.bias = nn.Parameter(source.bias.detach().clone()) if source.bias is not None else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.weight.detach().abs().mean(dim=1, keepdim=True).clamp_min(1e-8)
        quantized = (self.weight / scale).round().clamp(-1, 1) * scale
        w_ste = self.weight + (quantized - self.weight).detach()
        return F.linear(x, w_ste, self.bias)


class WTAPDenseLinear(nn.Module):
    """Masterless ternary matrix with dense sigma-delta evidence and factored second moments.

    The hold policy retains blocked outward evidence, matching the proposed actual-delta rule.
    The project policy is an explicit saturation ablation that discards blocked evidence.
    Trained weights are {-1,0,+1}; row scales and biases remain trainable real-valued auxiliaries.
    """

    def __init__(self, source: nn.Linear, boundary: str):
        super().__init__()
        if boundary not in ("hold", "project"):
            raise ValueError("unknown boundary policy")
        self.boundary = boundary
        w = source.weight.detach().float()
        scale = w.abs().mean(dim=1).clamp_min(1e-8)
        q = (w / scale[:, None]).round().clamp(-1, 1).to(torch.int8)
        self.register_buffer("trits", q)
        self.log_row_scale = nn.Parameter(scale.log())
        self.bias = nn.Parameter(source.bias.detach().clone()) if source.bias is not None else None
        self.register_buffer("evidence", torch.zeros_like(w, dtype=torch.float32))
        self.register_buffer("row_v", torch.zeros(w.shape[0], dtype=torch.float32))
        self.register_buffer("col_v", torch.zeros(w.shape[1], dtype=torch.float32))
        self.register_buffer("step_count", torch.zeros((), dtype=torch.int64))
        self.pending_grad: torch.Tensor | None = None
        self.last_update: dict[str, float] = {}

    @property
    def row_scale(self) -> torch.Tensor:
        return self.log_row_scale.exp()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.trits.to(dtype=x.dtype) * self.row_scale.to(dtype=x.dtype)[:, None]
        y = F.linear(x, w, self.bias)
        if self.training and y.requires_grad:
            x_saved = x.detach()
            def capture(grad_out: torch.Tensor) -> torch.Tensor:
                gx = grad_out.detach().reshape(-1, grad_out.shape[-1]).float()
                xx = x_saved.reshape(-1, x_saved.shape[-1]).float()
                gw = gx.transpose(0, 1) @ xx
                if self.pending_grad is None:
                    self.pending_grad = gw
                else:
                    self.pending_grad.add_(gw)
                return grad_out
            y.register_hook(capture)
        return y

    def clear_pending(self) -> None:
        self.pending_grad = None

    @torch.no_grad()
    def apply_wtap_update(self, lr_ratio: float) -> None:
        if self.pending_grad is None:
            return
        # Convert dL/dW to dL/d(trit) units; row_scale remains a separately trained parameter.
        g = self.pending_grad.float() * self.row_scale.detach().float()[:, None]
        self.step_count.add_(1)
        self.row_v.mul_(BETA2).add_(g.square().mean(dim=1), alpha=1.0 - BETA2)
        self.col_v.mul_(BETA2).add_(g.square().mean(dim=0), alpha=1.0 - BETA2)
        correction = 1.0 - BETA2 ** int(self.step_count.item())
        r = self.row_v / correction
        c = self.col_v / correction
        vhat = (r[:, None] * c[None, :]) / r.mean().clamp_min(1e-12)
        direction = g / (vhat.sqrt() + 1e-8)

        # Evidence is measured in peak-LR units so theta is stable through the LR schedule.
        a = self.evidence.mul(1.0 - 1.0 / TAU) - float(lr_ratio) * direction
        old = self.trits
        positive = (a >= THETA) & (old < 1)
        negative = (a <= -THETA) & (old > -1)
        delta = positive.to(torch.int8) - negative.to(torch.int8)
        new = old + delta
        residual = a - THETA * delta.float()

        blocked_positive = (a >= THETA) & (old == 1)
        blocked_negative = (a <= -THETA) & (old == -1)
        if self.boundary == "project":
            residual = torch.where(blocked_positive | blocked_negative, torch.zeros_like(residual), residual)

        self.trits.copy_(new)
        self.evidence.copy_(residual)
        n = self.trits.numel()
        self.last_update = {
            "flip_fraction": float((delta != 0).sum().item() / n),
            "blocked_fraction": float((blocked_positive | blocked_negative).sum().item() / n),
            "mean_abs_evidence": float(residual.abs().mean().item()),
            "zero_fraction": float((new == 0).sum().item() / n),
            "positive_fraction": float((new == 1).sum().item() / n),
            "negative_fraction": float((new == -1).sum().item() / n),
        }
        self.pending_grad = None


def replace_ff_linears(model: nn.Module, method: str) -> list[WTAPDenseLinear]:
    modules: list[WTAPDenseLinear] = []
    for block in model.core.blocks:
        ff = getattr(block, "ff", None)
        if not isinstance(ff, nn.Sequential):
            continue
        for i, layer in enumerate(list(ff)):
            if isinstance(layer, nn.Linear):
                if method == "ternary_ste":
                    ff[i] = TernarySTELinear(layer)
                elif method == "wtap_hold":
                    wrapped = WTAPDenseLinear(layer, "hold")
                    ff[i] = wrapped
                    modules.append(wrapped)
                elif method == "wtap_project":
                    wrapped = WTAPDenseLinear(layer, "project")
                    ff[i] = wrapped
                    modules.append(wrapped)
    if method.startswith("wtap") and not modules:
        raise RuntimeError("no COG feed-forward linears were replaced")
    return modules


def learning_rate(step: int) -> float:
    warm = max(1, round(STEPS * 0.03))
    decay = max(1, round(STEPS * 0.10))
    if step < warm:
        return PEAK_LR * (step + 1) / warm
    if step < STEPS - decay:
        return PEAK_LR
    frac = (step - (STEPS - decay) + 1) / decay
    return PEAK_LR * (1.0 - 0.9 * frac)


def clipped_global_norm(model: nn.Module, wtap: list[WTAPDenseLinear]) -> float:
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    extras = [m.pending_grad for m in wtap if m.pending_grad is not None]
    norm_sq = sum(float(g.detach().float().square().sum().item()) for g in grads + extras)
    norm = math.sqrt(norm_sq)
    if not math.isfinite(norm):
        raise RuntimeError("non-finite global gradient norm")
    coefficient = min(1.0, CLIP_NORM / (norm + 1e-12))
    if coefficient < 1.0:
        for g in grads:
            g.mul_(coefficient)
        for m in wtap:
            if m.pending_grad is not None:
                m.pending_grad.mul_(coefficient)
    return norm


def sample_batches(train: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 1701)
    return rng.integers(0, len(train) - CONTEXT - 1, size=(STEPS, BATCH), dtype=np.int64)


def evaluate(model: nn.Module, valid: np.ndarray, seed: int) -> dict[str, float]:
    rng = np.random.default_rng(seed + 99173)
    starts = rng.integers(0, len(valid) - CONTEXT - 1, size=EVAL_WINDOWS, dtype=np.int64)
    total_loss = 0.0
    total_correct = 0
    total_targets = 0
    model.eval()
    with torch.no_grad():
        for offset in range(0, EVAL_WINDOWS, BATCH):
            batch_starts = starts[offset:offset + BATCH]
            x = torch.from_numpy(np.stack([valid[s:s + CONTEXT + 1] for s in batch_starts]).astype(np.int64))
            z = logits(model, x[:, :-1])
            y = x[:, 1:]
            total_loss += float(F.cross_entropy(z.reshape(-1, 256), y.reshape(-1), reduction="sum").item())
            total_correct += int((z.argmax(-1) == y).sum().item())
            total_targets += int(y.numel())
    return {
        "validation_bpb": total_loss / total_targets / math.log(2.0),
        "validation_byte_accuracy": total_correct / total_targets,
        "validation_targets": total_targets,
    }


def flatten_state(value: Any) -> list[torch.Tensor]:
    if torch.is_tensor(value):
        return [value.detach().float().reshape(-1)]
    if isinstance(value, (tuple, list)):
        out: list[torch.Tensor] = []
        for item in value:
            out.extend(flatten_state(item))
        return out
    return []


def full_state_tensors(value: Any) -> list[torch.Tensor]:
    if torch.is_tensor(value):
        return [value]
    if isinstance(value, (tuple, list)):
        out: list[torch.Tensor] = []
        for item in value:
            out.extend(full_state_tensors(item))
        return out
    return []


def memory_probe(model: nn.Module, valid: np.ndarray) -> tuple[dict[str, Any], torch.Tensor]:
    length = min(1024, len(valid) - 1)
    sequence = torch.from_numpy(valid[:length].astype(np.int64))[None, :]
    split = length // 2
    model.eval()
    with torch.no_grad():
        full_logits, full_state = model(sequence, carry=True)
        _, left_state = model(sequence[:, :split], carry=True)
        right_logits, right_state = model(sequence[:, split:], state=left_state, carry=True)
    state_full_parts = flatten_state(full_state)
    state_split_parts = flatten_state(right_state)
    if not state_full_parts or len(state_full_parts) != len(state_split_parts):
        raise RuntimeError("COG state structure was not preserved")
    flat_full = torch.cat(state_full_parts)
    flat_split = torch.cat(state_split_parts)
    chunk_logit_error = float((full_logits[:, split:] - right_logits).abs().max().item())
    state_error = float((flat_full - flat_split).abs().max().item())
    state_bytes = sum(p.numel() * 4 for p in state_full_parts)
    dtypes = sorted({str(t.dtype) for t in full_state_tensors(full_state)})
    return ({
        "probe_bytes": length,
        "split_bytes": split,
        "chunked_continuation_max_logit_error": chunk_logit_error,
        "chunked_continuation_max_state_error": state_error,
        "state_tensor_bytes_fp32_equivalent": int(state_bytes),
        "state_dtypes": dtypes,
        "state_finite": bool(torch.isfinite(flat_full).all().item()),
        "state_l2_norm": float(flat_full.norm().item()),
    }, flat_full)


def model_storage_metrics(model: nn.Module, wtap: list[WTAPDenseLinear]) -> dict[str, Any]:
    selected = []
    for block in model.core.blocks:
        ff = getattr(block, "ff", None)
        if isinstance(ff, nn.Sequential):
            selected.extend(x for x in ff if isinstance(x, (nn.Linear, TernarySTELinear, WTAPDenseLinear)))
    n = sum((m.trits.numel() if isinstance(m, WTAPDenseLinear) else m.weight.numel()) for m in selected)
    if not selected:
        return {"ff_weight_count": 0}
    fp32_master_plus_adam = 12 * n
    fp32_training_with_grad = 16 * n
    if not wtap:
        return {
            "ff_weight_count": int(n),
            "fp32_parameter_plus_adam_bytes_for_ff": int(fp32_master_plus_adam),
            "fp32_parameter_adam_plus_gradient_bytes_for_ff": int(fp32_training_with_grad),
            "wtap_training_state_bytes_for_ff": None,
        }
    wtap_persistent = sum(
        m.trits.numel() * m.trits.element_size()
        + m.evidence.numel() * m.evidence.element_size()
        + m.row_v.numel() * m.row_v.element_size()
        + m.col_v.numel() * m.col_v.element_size()
        + m.log_row_scale.numel() * m.log_row_scale.element_size()
        for m in wtap
    )
    wtap_gradient = 4 * n
    wtap_training = wtap_persistent + wtap_gradient
    packed_5trit_bytes = sum((m.trits.numel() + 4) // 5 for m in wtap)
    return {
        "ff_weight_count": int(n),
        "ternary_weight_count": int(n),
        "fp32_parameter_plus_adam_bytes_for_ff": int(fp32_master_plus_adam),
        "fp32_parameter_adam_plus_gradient_bytes_for_ff": int(fp32_training_with_grad),
        "wtap_persistent_state_bytes_for_ff": int(wtap_persistent),
        "wtap_temporary_dense_gradient_bytes_for_ff": int(wtap_gradient),
        "wtap_training_state_bytes_for_ff": int(wtap_training),
        "wtap_packed_5trit_weight_bytes_estimate": int(packed_5trit_bytes),
        "wtap_vs_fp32_training_payload_ratio": float(wtap_training / fp32_training_with_grad),
        "note": "Expanded int8 trits + dense FP32 evidence, factored moments, log-scales and one dense temporary gradient; 5-trit packing is an estimate only.",
    }


def save_checkpoint(model: nn.Module, out: Path, run_id: str, metadata: dict[str, Any]) -> str:
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{run_id}.pt"
    torch.save({"state_dict": model.state_dict(), "metadata": metadata}, path)
    return sha256(path)


def train_one(
    base: nn.Module,
    method: str,
    train: np.ndarray,
    valid: np.ndarray,
    starts: np.ndarray,
    seed: int,
    arch: str,
    out_dir: Path,
) -> tuple[dict[str, Any], torch.Tensor]:
    model = copy.deepcopy(base).to(DEVICE)
    wtap = replace_ff_linears(model, method)
    groups = [
        {"params": [p for p in model.parameters() if p.ndim >= 2], "weight_decay": 0.01},
        {"params": [p for p in model.parameters() if p.ndim < 2], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(groups, lr=PEAK_LR, betas=(0.9, 0.95), eps=1e-8)
    curve: list[float] = []
    flip_history: list[float] = []

    for step in range(STEPS):
        for module in wtap:
            module.clear_pending()
        batch_starts = starts[step]
        batch = torch.from_numpy(
            np.stack([train[s:s + CONTEXT + 1] for s in batch_starts]).astype(np.int64)
        )
        model.train()
        optimizer.zero_grad(set_to_none=True)
        z = logits(model, batch[:, :-1])
        loss = F.cross_entropy(z.reshape(-1, 256), batch[:, 1:].reshape(-1))
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        loss.backward()
        grad_norm = clipped_global_norm(model, wtap)
        lr = learning_rate(step)
        for group in optimizer.param_groups:
            group["lr"] = lr
        if wtap:
            ratio = lr / PEAK_LR
            for module in wtap:
                # Apply the trit update with the row scale used to form this step's gradient.
                module.apply_wtap_update(ratio)
                if module.last_update:
                    flip_history.append(module.last_update["flip_fraction"])
        optimizer.step()
        curve.append(float(loss.detach().item()))

        if (step + 1) % 64 == 0:
            print(json.dumps({
                "event": "progress", "arch": arch, "seed": seed, "method": method,
                "step": step + 1, "loss": curve[-1], "gradient_norm": grad_norm,
            }), flush=True)

    metrics = evaluate(model, valid, seed)
    memory, state = memory_probe(model, valid)
    weight_stats: dict[str, float] = {}
    if wtap:
        for key in ("flip_fraction", "blocked_fraction", "mean_abs_evidence",
                    "zero_fraction", "positive_fraction", "negative_fraction"):
            vals = [m.last_update.get(key, 0.0) for m in wtap]
            weight_stats[key] = float(np.mean(vals))
    else:
        weight_stats = {"flip_fraction": 0.0}
    run_id = f"{arch}_{method}_{seed}"
    record = {
        "run_id": run_id,
        "architecture": arch,
        "method": method,
        "seed": seed,
        "device": "cpu",
        "updates": STEPS,
        "batch": BATCH,
        "context_bytes": CONTEXT,
        "training_targets": STEPS * BATCH * CONTEXT,
        "peak_lr": PEAK_LR,
        "training_loss_start": float(np.mean(curve[:16])),
        "training_loss_end": float(np.mean(curve[-16:])),
        "training_loss_curve": curve,
        **metrics,
        "memory_probe": memory,
        "weight_update_statistics": weight_stats,
        "mean_flip_fraction_over_updates": float(np.mean(flip_history)) if flip_history else 0.0,
        "storage": model_storage_metrics(model, wtap),
        "checkpoint_sha256": save_checkpoint(
            model, out_dir / "checkpoints", run_id,
            {"arch": arch, "method": method, "seed": seed, "dataset": "WikiText-2 raw v1"},
        ),
        "scientific_scope": "small pilot; not an admitted Woyengi training campaign",
    }
    return record, state


def main() -> None:
    torch.set_num_threads(min(2, os.cpu_count() or 1))
    torch.use_deterministic_algorithms(True)
    out_dir = HERE / "output"
    train, valid, data_meta = load_data(HERE / "data")
    print(json.dumps({"event": "dataset_loaded", **data_meta}), flush=True)

    records: list[dict[str, Any]] = []
    state_refs: dict[tuple[str, int], torch.Tensor] = {}
    state_vectors: dict[tuple[str, str, int], torch.Tensor] = {}

    for arch in ARCHITECTURES:
        for seed in SEEDS:
            torch.manual_seed(seed)
            base = build(arch, seed, context=CONTEXT, scale="calibration").to(DEVICE)
            starts = sample_batches(train, seed)
            for method in METHODS:
                record, state = train_one(base, method, train, valid, starts, seed, arch, out_dir)
                records.append(record)
                state_vectors[(arch, method, seed)] = state
                if method == "fp32":
                    state_refs[(arch, seed)] = state

    for record in records:
        key = (record["architecture"], record["seed"])
        current = state_vectors[(record["architecture"], record["method"], record["seed"])]
        reference = state_refs[key]
        cosine = F.cosine_similarity(current, reference, dim=0).item()
        relative_l2 = (current - reference).norm().item() / (reference.norm().item() + 1e-8)
        record["memory_probe"]["state_cosine_to_fp32_trained_reference"] = float(cosine)
        record["memory_probe"]["state_relative_l2_to_fp32_trained_reference"] = float(relative_l2)
        write_json(out_dir / "records" / f"{record['run_id']}.json", record)

    result = {
        "experiment_id": "WOYENGI-TERNARY-MATH-001-PILOT",
        "status": "COMPLETED_PILOT" if len(records) == len(ARCHITECTURES) * len(SEEDS) * len(METHODS) else "INCOMPLETE",
        "created_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        "git_commit": os.environ.get("GITHUB_SHA", "local-unpinned"),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "device": "CPU; no GPU kernel or throughput claim",
        "data": data_meta,
        "protocol": {
            "architectures": list(ARCHITECTURES),
            "methods": list(METHODS),
            "seeds": list(SEEDS),
            "updates_per_fit": STEPS,
            "fits": len(records),
            "training_targets_per_fit": STEPS * BATCH * CONTEXT,
            "total_training_targets": len(records) * STEPS * BATCH * CONTEXT,
            "context_bytes": CONTEXT,
            "global_batch": BATCH,
            "evaluation_windows_per_fit": EVAL_WINDOWS,
            "test_split_accessed": False,
            "dynamic_memory_state": "unquantized FP32; only COG feed-forward matrices are ternarized",
            "wtap_variant": "dense FP32 sigma-delta evidence; factored row/column second moments; threshold 16; leak 1-1/128",
            "ttf_relation": "TTF is a separate published low-rank-accumulator optimizer; this pilot is not a bit-for-bit TTF reproduction",
            "wd1_facpa_scope": "not tested; canonical WD-1/FACPA model adapter was not found in the inspected connected repositories",
        },
        "results": records,
        "claims_not_tested": [
            "physical ternary or int8 tensor-core kernel speedup",
            "GPU energy, throughput, or peak VRAM",
            "S3R-EC backward quantization",
            "Sigma-Delta sampler from the cited paper as a reproduction",
            "low-rank TTF optimizer reproduction",
            "WD-1 or FACPA model quality",
            "long-horizon agent task success",
            "canonical Veritas qualification or architecture promotion",
        ],
    }
    write_json(out_dir / "summary.json", result)
    print(json.dumps({
        "event": "pilot_complete", "summary": str(out_dir / "summary.json"),
        "fits": len(records), "total_targets": result["protocol"]["total_training_targets"],
    }), flush=True)


if __name__ == "__main__":
    main()
