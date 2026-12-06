"""One-thread CPU costs for supplied batch-one requests and frozen models.

No data are generated and no fitting or selection occurs here.  Diagnostic
histories and auxiliary support scoring are excluded from timed requests.
Serialization costs are explicitly separate from prefill/query/whole-request
costs.  Timing is not language-model token decode, GPU throughput, or energy.
"""
from __future__ import annotations

import copy
import io
import math
import platform
import random
import statistics
import time
from typing import Any

import torch


STREAM_RTOL = 2e-5
STREAM_ATOL = 2e-6


def _serialize_state(state) -> bytes:
    stream = io.BytesIO()
    torch.save({name: value.detach().cpu().clone() for name, value in state.items()}, stream)
    return stream.getvalue()


def _deserialize_state(blob: bytes):
    return torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)


def _serialize_checkpoint(model) -> bytes:
    stream = io.BytesIO()
    torch.save({
        "state_dict": {name: value.detach().cpu().clone() for name, value in model.state_dict().items()},
        "architecture": {
            "family": model.family, "ff": model.ff,
            "matrix_only_no_query_write": bool(getattr(model, "repair_matrix_only", False)),
        },
    }, stream)
    return stream.getvalue()


def _deserialize_checkpoint(blob: bytes, architecture):
    # Clone the supplied, known architecture rather than loading executable
    # module objects.  Timing includes this architecture copy and parameter
    # load.  The resulting model shares no parameter storage with its source.
    restored = copy.deepcopy(architecture)
    payload = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
    restored.load_state_dict(payload["state_dict"], strict=True)
    return restored.eval()


def _compare(expected, actual, *, exact: bool) -> dict[str, Any]:
    if set(expected) != set(actual):
        raise AssertionError("state/output names changed")
    errors = {}
    for name in expected:
        if expected[name].shape != actual[name].shape:
            raise AssertionError(f"shape changed for {name}")
        if not torch.isfinite(actual[name]).all():
            raise AssertionError(f"nonfinite value in {name}")
        errors[name] = float((expected[name] - actual[name]).abs().max())
        if exact:
            if not torch.equal(expected[name], actual[name]):
                raise AssertionError(f"bitwise restore parity failed for {name}; max_abs={errors[name]}")
        else:
            torch.testing.assert_close(
                expected[name], actual[name], rtol=STREAM_RTOL, atol=STREAM_ATOL,
                msg=lambda msg: f"frozen-source continuation tolerance failed for {name}: {msg}",
            )
    return {"passed": True, "bitwise_equal": all(value == 0 for value in errors.values()), "max_abs_by_tensor": errors}


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    location = (len(ordered) - 1) * q
    low, high = math.floor(location), math.ceil(location)
    return ordered[low] + (ordered[high] - ordered[low]) * (location - low)


def _cpu_name() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as stream:
            for line in stream:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


@torch.inference_mode()
def benchmark(
    models: dict[str, Any], inputs: dict[int, tuple], *, repeats: int = 40,
    warmups: int = 8, seed: int = 230612,
) -> dict[str, Any]:
    """Measure paired rounds on exactly the supplied 8/16-record requests.

    Each round randomizes arm order and operation order.  Results retain every
    measured elapsed time and the execution order.  All parity checks occur
    outside timing, and an out-of-tolerance check raises rather than producing
    a successful benchmark.  State and checkpoint round trips require exact
    equality; streamed encoding uses the unchanged 021 test tolerances.
    """
    if not models or set(inputs) != {8, 16}:
        raise ValueError("provide nonempty models and exactly 8/16-record inputs")
    if not isinstance(repeats, int) or repeats < 2 or not isinstance(warmups, int) or warmups < 1:
        raise ValueError("repeats >= 2 and warmups >= 1 are required")
    for records, tensors in inputs.items():
        if len(tensors) != 3:
            raise ValueError("each input must be (k, v, tokens)")
        k, v, tokens = tensors
        if k.shape != (1, records) or v.shape != k.shape or tokens.ndim != 2 or tokens.shape[0] != 1:
            raise ValueError("inputs must be batch-one with the declared record count")
        if any(t.device.type != "cpu" or t.dtype != torch.long for t in tensors):
            raise ValueError("input IDs must be CPU int64 tensors")
    for model in models.values():
        if any(p.device.type != "cpu" or p.dtype != torch.float32 for p in model.parameters()):
            raise ValueError("benchmark requires CPU FP32 model parameters")
    prior_threads = torch.get_num_threads()
    prior_training = {name: model.training for name, model in models.items()}
    torch.set_num_threads(1)
    for model in models.values():
        model.eval()
    result = {
        "schema": "cog_exact_payload_023.cpu_request_benchmark.v1",
        "scope": "packed-record prefill and compound-query answer; not LM token decode",
        "device": "cpu", "dtype": "float32", "torch": torch.__version__,
        "cpu": _cpu_name(), "platform": platform.platform(), "threads": 1,
        "batch_size": 1, "repetitions": repeats, "warmups": warmups,
        "randomization_seed": seed,
        "timing_unit": "milliseconds",
        "p95_method": "linear interpolation at index 0.95*(n-1)",
        "stream_rtol": STREAM_RTOL, "stream_atol": STREAM_ATOL,
        "serialization_scope": "CPU tensor clone + torch.save; torch.load(weights_only=True); checkpoint restore also copies known architecture and loads state_dict",
        "excluded_from_request_timing": ["data generation", "model load", "diagnostic traces", "support-score computation", "serialization"],
        "panels": {},
    }
    rng = random.Random(seed)
    try:
        for records, (k, v, tokens) in sorted(inputs.items()):
            operations, arm_rows = {}, {}
            for name, model in models.items():
                state = model.encode_prefix(k, v)
                saved_state = {key: value.clone() for key, value in state.items()}
                expected = model.answer(state, tokens)
                full = model(k, v, tokens)
                forward_receipt = _compare(expected, {key: full[key] for key in expected}, exact=False)
                _compare(saved_state, state, exact=True)
                state_blob = _serialize_state(state)
                loaded_state = _deserialize_state(state_blob)
                _compare(state, loaded_state, exact=True)
                state_restore_receipt = _compare(expected, model.answer(loaded_state, tokens), exact=True)
                checkpoint_blob = _serialize_checkpoint(model)
                loaded_model = _deserialize_checkpoint(checkpoint_blob, model)
                _compare(model.state_dict(), loaded_model.state_dict(), exact=True)
                checkpoint_receipt = _compare(expected, loaded_model.answer(loaded_state, tokens), exact=True)
                half = records // 2
                partial = model.encode_prefix(k[:, :half], v[:, :half])
                restored_partial = _deserialize_state(_serialize_state(partial))
                continued = loaded_model.encode_prefix(k[:, half:], v[:, half:], restored_partial)
                continued_state_receipt = _compare(state, continued, exact=False)
                continuation_receipt = _compare(expected, loaded_model.answer(continued, tokens), exact=False)
                # Default arguments bind each arm's tensors/model independently.
                operations[name] = {
                    "prefill_ms": lambda m=model: m.encode_prefix(k, v),
                    "query_answer_ms": lambda m=model, s=state: m.answer(s, tokens),
                    "whole_request_ms": lambda m=model: m.answer(m.encode_prefix(k, v), tokens),
                    "state_save_ms": lambda s=state: _serialize_state(s),
                    "state_restore_ms": lambda b=state_blob: _deserialize_state(b),
                    "checkpoint_save_ms": lambda m=model: _serialize_checkpoint(m),
                    "checkpoint_restore_ms": lambda b=checkpoint_blob, m=model: _deserialize_checkpoint(b, m),
                }
                for call in operations[name].values():
                    for _ in range(warmups):
                        call()
                arm_rows[name] = {
                    "family": model.family,
                    "matrix_only_no_query_write": bool(getattr(model, "repair_matrix_only", False)),
                    "parameter_count": sum(p.numel() for p in model.parameters()),
                    "parameter_logical_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
                    "state": model.state_bytes(state),
                    "serialized_state_bytes": len(state_blob),
                    "serialized_checkpoint_bytes": len(checkpoint_blob),
                    "parity": {
                        "forward_vs_cached": forward_receipt,
                        "state_roundtrip": state_restore_receipt,
                        "checkpoint_roundtrip": checkpoint_receipt,
                        "restored_continuation_state": continued_state_receipt,
                        "restored_continuation_outputs": continuation_receipt,
                    },
                    "raw_ms": {operation: [] for operation in operations[name]},
                }
            order_receipts = []
            for round_index in range(repeats):
                arm_order = list(models)
                rng.shuffle(arm_order)
                operation_orders = {}
                for name in arm_order:
                    operation_order = list(operations[name])
                    rng.shuffle(operation_order)
                    operation_orders[name] = operation_order
                    for operation in operation_order:
                        start = time.perf_counter_ns()
                        operations[name][operation]()
                        elapsed = (time.perf_counter_ns() - start) / 1e6
                        arm_rows[name]["raw_ms"][operation].append(elapsed)
                order_receipts.append({"round": round_index, "arm_order": arm_order, "operation_orders": operation_orders})
            for row in arm_rows.values():
                row["medians_ms"] = {name: statistics.median(values) for name, values in row["raw_ms"].items()}
                row["p95_ms"] = {name: _percentile(values, 0.95) for name, values in row["raw_ms"].items()}
            result["panels"][str(records)] = {"arms": arm_rows, "execution_order": order_receipts}
    finally:
        for name, model in models.items():
            model.train(prior_training[name])
        torch.set_num_threads(prior_threads)
    return result
