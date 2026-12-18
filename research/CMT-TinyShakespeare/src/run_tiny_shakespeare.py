"""Matched Tiny Shakespeare byte-level training for CMT and GQA controls."""
import argparse
import hashlib
import json
import math
import os
import platform
import random
import resource
import sys
import time
import urllib.request
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve()
ROOT = HERE.parents[3]
CMT2_DIR = ROOT / "research" / "CMT-002"
sys.path.insert(0, str(CMT2_DIR))
sys.path.insert(0, str(HERE.parent))

from model import Config, Transformer, state_payload
from model001_reference import build_reference_transformer

DATA_COMMIT = "6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e"
DATA_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/"
    + DATA_COMMIT + "/data/tinyshakespeare/input.txt"
)
ARMS = {
    "cmt001": ("contrast", 128, "independent CMT-001 equation reference"),
    "cmt002": ("contrast", 128, "CMT-002 trainable implementation"),
    "centroid": ("mean", 254, "equal-saturated-state-budget centroid control"),
    "full_gqa": ("full", 128, "full-context GQA Transformer control"),
    "local_gqa": ("local", 128, "512-byte local GQA control"),
}
SEEDS = (17, 29, 43)
CONTEXT = 1024
BATCH = 2
TARGETS_PER_SEED = 262144
EVAL_WINDOWS = 32
MERGE_PREFIX_BYTES = 8768


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_corpus():
    request = urllib.request.Request(
        DATA_URL, headers={"User-Agent": "Woyengi-CMT-TinyShakespeare/1.0"}
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        raw = response.read()
    if len(raw) < 100000:
        raise RuntimeError(f"Unexpected Tiny Shakespeare payload: {len(raw)} bytes")
    split = int(len(raw) * 0.90)
    train_bytes, validation_bytes = raw[:split], raw[split:]
    if len(train_bytes) <= CONTEXT + 1 or len(validation_bytes) <= MERGE_PREFIX_BYTES + 257:
        raise RuntimeError("Corpus split too small for configured context and merge diagnostic")
    return raw, train_bytes, validation_bytes


def build_config(arm):
    mode, max_cells, _ = ARMS[arm]
    return Config(vocab=256, mode=mode, max_cells=max_cells)


def build_model(arm, config):
    if arm == "cmt001":
        return build_reference_transformer(config)
    return Transformer(config)


def initial_state_hash(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(json.dumps(list(value.shape)).encode("ascii"))
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def make_training_tape(data, seed, context, batch, target_count):
    per_step = context * batch
    if target_count % per_step:
        raise ValueError("target count must be divisible by context * batch")
    steps = target_count // per_step
    max_start = len(data) - context - 1
    rng = random.Random(seed)
    starts = [rng.randrange(max_start) for _ in range(steps * batch)]
    digest = hashlib.sha256()
    for start in starts:
        digest.update(start.to_bytes(8, "little", signed=False))
        digest.update(data[start:start + context + 1])
    return starts, digest.hexdigest(), steps


def make_batch(data, starts, context, device):
    rows = [list(data[start:start + context + 1]) for start in starts]
    if any(len(row) != context + 1 for row in rows):
        raise RuntimeError("short training row")
    return torch.tensor(rows, dtype=torch.long, device=device)


def make_validation_starts(data, context, count):
    max_start = len(data) - context - 1
    rng = random.Random(2903)
    return [rng.randrange(max_start) for _ in range(count)]


@torch.inference_mode()
def evaluate(model, data, starts, context, device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_targets = 0
    for offset in range(0, len(starts), BATCH):
        batch_starts = starts[offset:offset + BATCH]
        tokens = make_batch(data, batch_starts, context, device)
        logits = model(tokens[:, :-1])
        targets = tokens[:, 1:]
        loss_sum = F.cross_entropy(
            logits.reshape(-1, 256), targets.reshape(-1), reduction="sum"
        )
        total_loss += float(loss_sum)
        total_correct += int(logits.argmax(dim=-1).eq(targets).sum())
        total_targets += targets.numel()
    return {
        "validation_bytes": total_targets,
        "validation_bpb": total_loss / total_targets / math.log(2.0),
        "validation_accuracy": total_correct / total_targets,
    }


def parity_check():
    config = Config(vocab=256, mode="contrast", max_cells=128)
    torch.manual_seed(9017)
    reference = build_reference_transformer(config).eval()
    torch.manual_seed(9017)
    native = Transformer(config).eval()
    for (name_a, value_a), (name_b, value_b) in zip(
        reference.state_dict().items(), native.state_dict().items()
    ):
        if name_a != name_b or not torch.equal(value_a, value_b):
            raise AssertionError("CMT-001/CMT-002 initial parameter parity failed")
    data = (b"Reference and native CMT use the same byte tape. " * 32)[:CONTEXT + 1]
    tokens = torch.tensor([list(data)], dtype=torch.long)
    with torch.inference_mode():
        y_ref = reference(tokens[:, :-1])
        y_native = native(tokens[:, :-1])
    max_abs = float((y_ref - y_native).abs().max())
    if not torch.allclose(y_ref, y_native, atol=3e-5, rtol=3e-5):
        raise AssertionError(f"CMT-001/CMT-002 forward parity failed: {max_abs}")
    return {"parameter_bitwise_equal": True, "forward_max_abs": max_abs}


@torch.inference_mode()
def long_merge_diagnostic(model, validation_bytes, device):
    prefix = validation_bytes[:MERGE_PREFIX_BYTES]
    tail = validation_bytes[MERGE_PREFIX_BYTES:MERGE_PREFIX_BYTES + 257]
    state = None
    started = time.perf_counter()
    for offset in range(0, MERGE_PREFIX_BYTES, 64):
        chunk = torch.tensor(
            [list(prefix[offset:offset + 64])], dtype=torch.long, device=device
        )
        _, state = model(chunk, state, return_state=True)
    tail_tokens = torch.tensor([list(tail[:256])], dtype=torch.long, device=device)
    targets = torch.tensor([list(tail[1:])], dtype=torch.long, device=device)
    logits = model(tail_tokens, state=state)
    loss = F.cross_entropy(logits.reshape(-1, 256), targets.reshape(-1))
    max_cell = max(cell.n for cell in state[0].cells) if state[0].cells else 0
    if len(state[0].cells) != 128 or max_cell < 128:
        raise AssertionError(
            f"expected first forced coarsening: cells={len(state[0].cells)}, "
            f"largest_cell={max_cell}"
        )
    return {
        "status": "PASS",
        "prefix_bytes": MERGE_PREFIX_BYTES,
        "scored_next_bytes": 256,
        "archive_cells_per_layer": len(state[0].cells),
        "largest_interval_bytes": max_cell,
        "raw_recent_bytes": state[0].k.shape[2],
        "carried_tensor_bytes": state_payload(state),
        "tail_bpb": float(loss) / math.log(2.0),
        "seconds": time.perf_counter() - started,
    }


def train_seed(arm, seed, train_bytes, validation_bytes, corpus_sha, corpus_size,
               output_dir, save_weights):
    config = build_config(arm)
    torch.manual_seed(seed)
    model = build_model(arm, config).to("cpu")
    if model.parameters_count() != 17212800:
        raise AssertionError(
            f"unexpected parameter count for {arm}: {model.parameters_count()}"
        )
    initial_hash = initial_state_hash(model)
    starts, tape_hash, steps = make_training_tape(
        train_bytes, seed, CONTEXT, BATCH, TARGETS_PER_SEED
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=3e-4, betas=(0.9, 0.95),
        weight_decay=0.1, foreach=False
    )
    model.train()
    active_seconds = 0.0
    last_loss = None
    targets_seen = 0
    log_path = output_dir / f"seed-{seed}.train.jsonl"
    with open(log_path, "w", encoding="utf-8") as log:
        for step in range(steps):
            batch_starts = starts[step * BATCH:(step + 1) * BATCH]
            tokens = make_batch(train_bytes, batch_starts, CONTEXT, "cpu")
            optimizer.zero_grad(set_to_none=True)
            started = time.perf_counter()
            logits = model(tokens[:, :-1])
            loss = F.cross_entropy(
                logits.reshape(-1, 256), tokens[:, 1:].reshape(-1)
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"nonfinite loss in {arm}, seed {seed}, step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            active_seconds += time.perf_counter() - started
            targets_seen += tokens[:, 1:].numel()
            last_loss = float(loss.detach())
            if (step + 1) % 16 == 0 or step + 1 == steps:
                row = {
                    "arm": arm, "seed": seed, "step": step + 1,
                    "targets_seen": targets_seen,
                    "train_bpb": last_loss / math.log(2.0),
                    "active_seconds": active_seconds,
                }
                line = json.dumps(row, sort_keys=True)
                print(line, flush=True)
                log.write(line + "\n")
                log.flush()

    validation_starts = make_validation_starts(
        validation_bytes, CONTEXT, EVAL_WINDOWS
    )
    validation = evaluate(model, validation_bytes, validation_starts, CONTEXT, "cpu")
    receipt = {
        "arm": arm,
        "arm_description": ARMS[arm][2],
        "seed": seed,
        "source": {
            "cmt002_model_sha256": sha256_file(CMT2_DIR / "model.py"),
            "cmt001_reference_sha256": sha256_file(HERE.parent / "model001_reference.py"),
            "runner_sha256": sha256_file(HERE),
        },
        "dataset": {
            "url": DATA_URL,
            "upstream_commit": DATA_COMMIT,
            "raw_sha256": corpus_sha,
            "raw_bytes": corpus_size,
            "split": "contiguous first 90% train / final 10% validation",
            "train_bytes": len(train_bytes),
            "validation_bytes": len(validation_bytes),
        },
        "config": asdict(config),
        "parameters": model.parameters_count(),
        "initial_state_sha256": initial_hash,
        "training": {
            "context_bytes": CONTEXT,
            "batch_size": BATCH,
            "target_bytes": TARGETS_PER_SEED,
            "targets_seen": targets_seen,
            "optimizer_steps": steps,
            "training_tape_sha256": tape_hash,
            "active_seconds": active_seconds,
            "target_bytes_per_active_second": targets_seen / max(active_seconds, 1e-9),
            "final_train_bpb": last_loss / math.log(2.0),
        },
        "validation": validation,
        "environment": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "device": "GitHub-hosted CPU runner",
            "threads": torch.get_num_threads(),
            "deterministic_algorithms": True,
            "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        },
    }
    if save_weights:
        checkpoint_path = output_dir / f"seed-{seed}.model.pt"
        torch.save(
            {
                "arm": arm, "seed": seed, "config": asdict(config),
                "source_sha256": receipt["source"],
                "dataset_sha256": corpus_sha,
                "training_tape_sha256": tape_hash,
                "model": model.state_dict(),
            },
            checkpoint_path,
        )
        receipt["checkpoint"] = {
            "file": checkpoint_path.name,
            "sha256": sha256_file(checkpoint_path),
            "retention_note": "Actions artifact; seed 17 checkpoint retained with this run",
        }
        if arm in ("cmt001", "cmt002"):
            receipt["long_merge_diagnostic"] = long_merge_diagnostic(
                model.eval(), validation_bytes, "cpu"
            )
    receipt_path = output_dir / f"seed-{seed}.receipt.json"
    receipt_path.write_text(
        json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)

    raw, train_bytes, validation_bytes = load_corpus()
    corpus_sha = sha256_bytes(raw)
    args.output.mkdir(parents=True, exist_ok=True)

    parity = parity_check() if args.arm == "cmt001" else None
    receipts = [
        train_seed(
            args.arm, seed, train_bytes, validation_bytes, corpus_sha, len(raw),
            args.output, save_weights=(seed == 17)
        )
        for seed in SEEDS
    ]

    bpb = [item["validation"]["validation_bpb"] for item in receipts]
    mean_bpb = sum(bpb) / len(bpb)
    summary = {
        "campaign": "CMT-TINY-SHAKESPEARE-001",
        "arm": args.arm,
        "arm_description": ARMS[args.arm][2],
        "status": "COMPLETE",
        "seeds": list(SEEDS),
        "parameters_per_model": 17212800,
        "total_target_bytes_per_arm": TARGETS_PER_SEED * len(SEEDS),
        "context_bytes": CONTEXT,
        "validation_bpb_mean": mean_bpb,
        "validation_bpb_population_sd": (
            sum((value - mean_bpb) ** 2 for value in bpb) / len(bpb)
        ) ** 0.5,
        "per_seed_receipts": [f"seed-{seed}.receipt.json" for seed in SEEDS],
        "cmt001_cmt002_reference_parity": parity,
        "claim_boundary": (
            "Tiny Shakespeare byte-level pilot only; three training seeds per arm. "
            "Not a broad language-model quality claim. CMT-001 and CMT-002 instantiate "
            "the same two-pole contrast-memory mechanism; CMT-001 is independently "
            "coded here to test implementation parity, not treated as a second architecture."
        ),
    }
    (args.output / "arm-summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
