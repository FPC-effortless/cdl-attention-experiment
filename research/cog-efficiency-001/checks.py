"""Correctness gates and retained-state accounting for COG-EFFICIENCY-001.

The absolute tolerance is fixed to the original model's 2e-4 gate.  These
checks never rewrite, compact, or optimize the reference model or its state.
The persistence check is a serialization round trip, not a power-loss test.
"""
from __future__ import annotations

from pathlib import Path
import tempfile
from typing import Any

import torch


ABS_TOLERANCE = 2e-4
PROMPT_TOKENS = 273
MAX_CONTINUATION_TOKENS = 32
# Prefixes cross the convolution, delta, scan, and sliding-cache boundaries.
CHUNK_ENDS = (1, 7, 31, 32, 33, 63, 64, 65, 127, 255, 256, 257, 273)


def _tensors(value: Any):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from _tensors(child)
    elif isinstance(value, (tuple, list)):
        for child in value:
            yield from _tensors(child)


def storage_stats(state: Any) -> dict[str, int]:
    """Count tensor leaves and their actual retained backing allocations.

    ``logical_bytes`` sums numel*element_size for every tensor leaf.  Aliased
    leaves therefore appear separately there. ``unique_storage_bytes`` counts
    each backing storage once, including any unused prefix/suffix retained by
    a view. It is neither allocator reservation nor whole-process RAM.
    """
    logical = 0
    count = 0
    storages = {}
    for tensor in _tensors(state):
        count += 1
        logical += tensor.numel() * tensor.element_size()
        storage = tensor.untyped_storage()
        key = (str(tensor.device), storage.data_ptr(), storage.nbytes())
        storages[key] = storage.nbytes()
    return {
        "logical_bytes": logical,
        "unique_storage_bytes": sum(storages.values()),
        "tensor_count": count,
        "unique_storage_count": len(storages),
    }


def compact_clone(state: Any) -> Any:
    """Explicit diagnostic: copy each tensor leaf into compact storage.

    This is deliberately never called by check_model or the reference timing
    path. It may change aliasing and must not be substituted silently.
    """
    if isinstance(state, torch.Tensor):
        return state.detach().clone(memory_format=torch.contiguous_format)
    if isinstance(state, dict):
        return {key: compact_clone(value) for key, value in state.items()}
    if isinstance(state, tuple):
        return tuple(compact_clone(value) for value in state)
    if isinstance(state, list):
        return [compact_clone(value) for value in state]
    return state


def _finite(value: Any) -> bool:
    return all(bool(torch.isfinite(tensor).all()) for tensor in _tensors(value))


def _equal(left: Any, right: Any) -> bool:
    if isinstance(left, torch.Tensor):
        return (
            isinstance(right, torch.Tensor)
            and left.dtype == right.dtype
            and left.shape == right.shape
            and bool(torch.equal(left, right))
        )
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            _equal(left[key], right[key]) for key in left
        )
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(
            _equal(a, b) for a, b in zip(left, right)
        )
    return left == right


def _compare(reference: torch.Tensor, candidate: torch.Tensor) -> dict:
    if reference.shape != candidate.shape:
        return {
            "passed": False,
            "error": "logit_shape_mismatch",
            "reference_shape": list(reference.shape),
            "candidate_shape": list(candidate.shape),
        }
    finite = _finite((reference, candidate))
    if not finite:
        return {"passed": False, "finite": False, "max_abs_error": None}
    error = float((reference - candidate).abs().max())
    return {
        "passed": error <= ABS_TOLERANCE,
        "finite": True,
        "max_abs_error": error,
        "argmax_disagreements": int(
            (reference.argmax(-1) != candidate.argmax(-1)).sum()
        ),
        "positions": reference.shape[0] * reference.shape[1],
    }


def check_model(model, ids: torch.Tensor, tempdir: str | Path) -> dict:
    """Gate trained CPU inference against the unchanged full-sequence API.

    ids is a shared, deterministic held-out tensor shaped [1, >=274].  The
    first 273 tokens form the prompt; up to 32 following tokens test resume.
    Exceptions within a gate become explicit failed records, never PASS or
    missing timing rows. Invalid caller inputs raise ValueError.
    """
    if ids.device.type != "cpu" or ids.ndim != 2 or ids.shape[0] != 1:
        raise ValueError("check_model requires CPU ids shaped [1, >=274]")
    if ids.shape[1] <= PROMPT_TOKENS:
        raise ValueError("check_model requires at least 274 input tokens")
    if any(parameter.device.type != "cpu" for parameter in model.parameters()):
        raise ValueError("this preregistered correctness gate is CPU-only")
    Path(tempdir).mkdir(parents=True, exist_ok=True)
    continuation_tokens = min(MAX_CONTINUATION_TOKENS, ids.shape[1] - PROMPT_TOKENS)
    prompt = ids[:, :PROMPT_TOKENS]
    continuation = ids[:, PROMPT_TOKENS:PROMPT_TOKENS + continuation_tokens]
    report = {
        "passed": False,
        "tolerance_abs": ABS_TOLERANCE,
        "tolerance_relative": 0.0,
        "prompt_tokens": PROMPT_TOKENS,
        "continuation_tokens": continuation_tokens,
        "chunk_ends": list(CHUNK_ENDS),
        "checks": {},
        "state_memory": {},
    }
    was_training = model.training
    model.eval()

    def record(name, operation):
        try:
            result = operation()
            if "passed" not in result:
                raise ValueError("gate omitted its pass/fail decision")
            report["checks"][name] = result
        except Exception as exc:
            report["checks"][name] = {
                "passed": False,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }

    try:
        with torch.inference_mode():
            try:
                reference, state = model(prompt, carry=True)
            except Exception as exc:
                report["checks"]["full_forward"] = {
                    "passed": False,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
                return report
            report["checks"]["full_finite"] = {"passed": _finite((reference, state))}
            report["state_memory"]["after_full_prefill"] = storage_stats(state)

            def chunked():
                outputs = []
                carried = None
                start = 0
                for end in CHUNK_ENDS:
                    logits, carried = model(prompt[:, start:end], carried, carry=True)
                    outputs.append(logits)
                    start = end
                result = _compare(reference, torch.cat(outputs, dim=1))
                result["state_finite"] = _finite(carried)
                result["passed"] = result["passed"] and result["state_finite"]
                report["state_memory"]["after_irregular_prefill"] = storage_stats(carried)
                return result

            record("irregular_chunk_parity", chunked)

            def single_token():
                outputs = []
                carried = None
                for position in range(PROMPT_TOKENS):
                    logits, carried = model(prompt[:, position:position + 1], carried, carry=True)
                    outputs.append(logits)
                result = _compare(reference, torch.cat(outputs, dim=1))
                result["state_finite"] = _finite(carried)
                result["passed"] = result["passed"] and result["state_finite"]
                report["state_memory"]["after_single_token_prefill"] = storage_stats(carried)
                return result

            record("single_token_parity", single_token)

            def causal_prefix():
                boundary = 136
                changed = prompt.clone()
                changed[:, boundary:] = (changed[:, boundary:] + 1) % model.c.vocab
                perturbed = model(changed)
                result = _compare(reference[:, :boundary], perturbed[:, :boundary])
                result["unchanged_prefix_tokens"] = boundary
                return result

            record("causal_prefix", causal_prefix)

            def serialization_resume():
                with tempfile.TemporaryDirectory(prefix="state-check-", dir=tempdir) as directory:
                    path = Path(directory) / "state.pt"
                    torch.save({"format_version": 1, "state": state}, path)
                    size = path.stat().st_size
                    loaded = torch.load(path, map_location="cpu", weights_only=True)
                restored = loaded["state"]
                state_equal = _equal(state, restored)
                expected_logits, expected_state = model(continuation, state, carry=True)
                resumed_logits, resumed_state = model(continuation, restored, carry=True)
                logits_equal = _equal(expected_logits, resumed_logits)
                final_state_equal = _equal(expected_state, resumed_state)
                finite = _finite((expected_logits, resumed_logits, expected_state, resumed_state))
                comparison = _compare(expected_logits, resumed_logits)
                return {
                    "passed": state_equal and logits_equal and final_state_equal and finite,
                    "roundtrip_state_exact": state_equal,
                    "continued_logits_exact": logits_equal,
                    "continued_state_exact": final_state_equal,
                    "finite": finite,
                    "max_abs_error": comparison.get("max_abs_error"),
                    "serialized_bytes": size,
                    "test_scope": "same-process serialization round trip; no power-loss claim",
                }

            record("serialization_resume", serialization_resume)
    finally:
        model.train(was_training)
    report["passed"] = all(check["passed"] for check in report["checks"].values())
    return report
