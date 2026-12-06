"""State accounting and identical eager serving measurements for every arm.

Logical tensor sizes and unique backing allocations are separate quantities.
compact_clone is an inference/session-boundary operation: it deliberately
detaches autograd history, and must not be inserted into training recurrence.
"""

from __future__ import annotations

import copy
from dataclasses import fields, is_dataclass
import statistics
import time
from typing import Any, Callable

import numpy as np
import torch


def compact_clone(value: Any) -> Any:
    """Copy a state into independently owned contiguous, detached tensors.

    Container shape and dataclass metadata, including BusState.phase/epoch,
    are preserved. Repeated tensor references become separate logical copies.
    """
    if torch.is_tensor(value):
        return value.detach().clone(memory_format=torch.contiguous_format)
    if is_dataclass(value) and not isinstance(value, type):
        result = copy.copy(value)
        for field in fields(value):
            object.__setattr__(result, field.name, compact_clone(getattr(value, field.name)))
        return result
    if isinstance(value, dict):
        return type(value)((key, compact_clone(item)) for key, item in value.items())
    if isinstance(value, tuple):
        items = [compact_clone(item) for item in value]
        return type(value)(*items) if hasattr(value, "_fields") else tuple(items)
    if isinstance(value, list):
        return [compact_clone(item) for item in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"Unsupported state value: {type(value).__name__}")


def _tensor_leaves(value: Any):
    if torch.is_tensor(value):
        yield value
    elif is_dataclass(value) and not isinstance(value, type):
        for field in fields(value):
            yield from _tensor_leaves(getattr(value, field.name))
    elif isinstance(value, dict):
        for item in value.values():
            yield from _tensor_leaves(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _tensor_leaves(item)


def storage_stats(value: Any) -> dict[str, int]:
    """Count leaf tensor bytes and unique retained untyped storage bytes.

    Logical bytes count every tensor reference, so aliasing remains visible.
    Backing storage is deduplicated by device and allocation address. These
    quantities exclude Python/container overhead and CUDA allocator reserves.
    """
    tensors = list(_tensor_leaves(value))
    storages = {
        (str(tensor.device), tensor.untyped_storage().data_ptr()):
        tensor.untyped_storage().nbytes()
        for tensor in tensors
    }
    retained = sum(storages.values())
    return {
        "logical_bytes": sum(t.numel() * t.element_size() for t in tensors),
        "backing_storage_bytes": retained,
        "retained_bytes": retained,
        "tensor_count": len(tensors),
        "unique_tensor_count": len({id(tensor) for tensor in tensors}),
        "storage_count": len(storages),
    }


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _measure(device: torch.device, operation: Callable):
    _sync(device)
    allocated = None
    if device.type == "cuda":
        allocated = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter_ns()
    result = operation()
    _sync(device)
    milliseconds = (time.perf_counter_ns() - start) / 1e6
    memory = None
    if device.type == "cuda":
        peak = torch.cuda.max_memory_allocated(device)
        memory = {
            "allocated_at_start_bytes": allocated,
            "peak_allocated_bytes": peak,
            "peak_incremental_bytes": max(0, peak - allocated),
        }
    return result, milliseconds, memory


def _state_close(left: Any, right: Any, atol: float, rtol: float) -> tuple[bool, float]:
    """Check tensor leaves and all non-tensor state metadata recursively."""
    if torch.is_tensor(left):
        if not torch.is_tensor(right) or left.shape != right.shape or left.dtype != right.dtype:
            return False, float("inf")
        if left.is_floating_point() or left.is_complex():
            error = float((left - right).abs().max()) if left.numel() else 0.0
            return torch.allclose(left, right, atol=atol, rtol=rtol), error
        return torch.equal(left, right), 0.0 if torch.equal(left, right) else float("inf")
    if type(left) is not type(right):
        return False, float("inf")
    if is_dataclass(left) and not isinstance(left, type):
        pairs = [(getattr(left, f.name), getattr(right, f.name)) for f in fields(left)]
    elif isinstance(left, dict):
        if left.keys() != right.keys():
            return False, float("inf")
        pairs = [(left[key], right[key]) for key in left]
    elif isinstance(left, (tuple, list)):
        if len(left) != len(right):
            return False, float("inf")
        pairs = list(zip(left, right))
    else:
        return left == right, 0.0 if left == right else float("inf")
    outcomes = [_state_close(a, b, atol, rtol) for a, b in pairs]
    return all(passed for passed, _ in outcomes), max((error for _, error in outcomes), default=0.0)


def _policy_parity(model, tokens, context, decode_tokens, atol=1e-6, rtol=1e-5):
    _, raw = model(tokens[:, :context], carry=True)
    compact = compact_clone(raw)
    max_logit_error = 0.0
    passed = True
    for step in range(context, context + decode_tokens):
        raw_logits, raw = model(tokens[:, step:step + 1], raw, carry=True)
        compact_logits, compact = model(tokens[:, step:step + 1], compact, carry=True)
        compact = compact_clone(compact)
        max_logit_error = max(max_logit_error, float((raw_logits - compact_logits).abs().max()))
        passed = passed and torch.allclose(raw_logits, compact_logits, atol=atol, rtol=rtol)
    state_passed, state_error = _state_close(raw, compact, atol, rtol)
    return {
        "passed": bool(passed and state_passed),
        "decode_tokens": decode_tokens,
        "max_logit_abs_error": max_logit_error,
        "max_state_abs_error": state_error,
        "atol": atol,
        "rtol": rtol,
    }


def _decode(model, tokens, context, decode_tokens, state, compact):
    logits = None
    for step in range(context, context + decode_tokens):
        logits, state = model(tokens[:, step:step + 1], state, carry=True)
        if compact:
            state = compact_clone(state)
    return logits, state


@torch.inference_mode()
def benchmark_model(
    model,
    validation: np.ndarray,
    device,
    contexts=(128, 512, 1024),
    repeats=3,
    decode_tokens=16,
) -> dict:
    """Measure B=1 prefill and teacher-forced cached decoding, without training.

    Each context has one discarded warmup plus repeats timed samples. Raw
    state and compact-after-every-token policies are measured separately;
    prefill-to-compact cloning is a separate phase. CUDA peaks are reset for
    every measured phase, including cloning. Model mode is restored on exit.
    """
    device = torch.device(device)
    contexts = tuple(int(length) for length in contexts)
    if not contexts or min(contexts) < 1 or repeats < 1 or decode_tokens < 1:
        raise ValueError("Positive contexts, repeats and decode_tokens required")
    validation = np.asarray(validation)
    if validation.ndim != 1 or validation.dtype != np.uint8:
        raise ValueError("Expected a one-dimensional uint8 byte stream")
    if len(validation) < max(contexts) + decode_tokens:
        raise ValueError("Byte stream is too short for requested contexts and decode")
    if next(model.parameters()).device != device:
        # An unindexed cuda device denotes the current device.
        expected = torch.device("cuda", torch.cuda.current_device()) if device == torch.device("cuda") else device
        if next(model.parameters()).device != expected:
            raise ValueError("Move the model to the requested device before benchmarking")
    previous_training = model.training
    model.eval()
    rows = []
    try:
        for length in contexts:
            tokens = torch.from_numpy(validation[:length + decode_tokens].astype(np.int64)).to(device)[None]
            parity = _policy_parity(model, tokens, length, decode_tokens)
            if not parity["passed"]:
                raise AssertionError(f"Compact-state continuation failed at context {length}: {parity}")
            samples = {key: [] for key in ("prefill_raw_ms", "compact_clone_ms", "decode_raw_ms_per_token", "decode_compact_ms_per_token")}
            peaks = {key: [] for key in ("prefill_raw", "compact_clone", "decode_raw", "decode_compact")}
            for repeat in range(repeats + 1):
                prefill, ms, memory = _measure(device, lambda: model(tokens[:, :length], carry=True))
                prefill_logits, raw = prefill
                del prefill, prefill_logits
                raw_stats = storage_stats(raw)
                compact, clone_ms, clone_memory = _measure(device, lambda: compact_clone(raw))
                compact_stats = storage_stats(compact)
                # A box transfers ownership to the measured operation; no old
                # raw state stays alive solely through a Python closure.
                raw_box = [raw]
                compact_box = [compact]
                del raw, compact
                timings = {}
                memories = {}
                final_stats = {}
                order = (False, True) if repeat % 2 == 0 else (True, False)
                for use_compact in order:
                    box = compact_box if use_compact else raw_box
                    output, elapsed, peak = _measure(
                        device,
                        lambda: _decode(model, tokens, length, decode_tokens, box.pop(), use_compact),
                    )
                    policy = "compact" if use_compact else "raw"
                    timings[policy] = elapsed / decode_tokens
                    memories[policy] = peak
                    final_stats[policy] = storage_stats(output[1])
                    del output
                if repeat:
                    samples["prefill_raw_ms"].append(ms)
                    samples["compact_clone_ms"].append(clone_ms)
                    samples["decode_raw_ms_per_token"].append(timings["raw"])
                    samples["decode_compact_ms_per_token"].append(timings["compact"])
                    peaks["prefill_raw"].append(memory)
                    peaks["compact_clone"].append(clone_memory)
                    peaks["decode_raw"].append(memories["raw"])
                    peaks["decode_compact"].append(memories["compact"])
            row = {"context": length, "parity": parity, "prefill_raw_state": raw_stats, "prefill_compact_state": compact_stats, "final_raw_state": final_stats["raw"], "final_compact_state": final_stats["compact"], "cuda_phase_memory_samples": peaks}
            for name, values in samples.items():
                row[name + "_samples"] = values
                row[name + "_median"] = statistics.median(values)
            row["prefill_raw_tokens_per_s"] = length * 1000 / row["prefill_raw_ms_median"]
            row["decode_raw_tokens_per_s"] = 1000 / row["decode_raw_ms_per_token_median"]
            row["decode_compact_tokens_per_s"] = 1000 / row["decode_compact_ms_per_token_median"]
            rows.append(row)
    finally:
        model.train(previous_training)
    return {
        "schema": "cog-walsh002-runtime-v1",
        "batch": 1,
        "device": str(device),
        "dtype": str(next(model.parameters()).dtype),
        "cpu_threads": torch.get_num_threads(),
        "warmup_samples_discarded_per_context": 1,
        "timed_repeats": repeats,
        "decode_tokens": decode_tokens,
        "decoding": "teacher-forced, cached, eager; no sampling or tokenization",
        "compact_policy": "clone/detach after prefill and after every generated-state step; timed decode includes these per-step clones",
        "memory_scope": "CUDA per-phase peaks above allocated baseline; absolute peaks include model and benchmark fixture; CPU phase peaks unavailable; tensor storage excludes Python objects and allocator reserves",
        "contexts": rows,
    }
