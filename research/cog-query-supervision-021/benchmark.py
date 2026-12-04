"""Whole-request and cache profiling for the compound-query task, not LM decode."""
from __future__ import annotations
import io
import random
import statistics
import time

import torch
from data import make_batch


def _sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)


def _timed(call, device):
    _sync(device)
    start = time.perf_counter()
    result = call()
    _sync(device)
    return result, (time.perf_counter() - start) * 1000


@torch.inference_mode()
def benchmark_model(model, seed, device, repetitions=15):
    model.eval()
    rows = []
    for records in (8, 16):
        for batch_size in (1, 32):
            batch = make_batch(seed + 7100000, 0, batch_size, records,
                               "dev", 0.0).to(device)
            state = model.encode_prefix(batch.k, batch.v)
            expected = model.answer(state, batch.tokens)
            operations = {
                "prefill_ms": lambda: model.encode_prefix(batch.k, batch.v),
                "query_answer_ms": lambda: model.answer(state, batch.tokens),
                "whole_request_ms": lambda: model.answer(model.encode_prefix(batch.k, batch.v), batch.tokens),
            }
            for call in operations.values():
                for _ in range(3):
                    call()
            _sync(device)
            measures = {name: [] for name in operations}
            order = random.Random(seed + records * 10 + batch_size)
            for _ in range(repetitions):
                names = list(operations)
                order.shuffle(names)
                for name in names:
                    _, elapsed = _timed(operations[name], device)
                    measures[name].append(elapsed)
            saves, restores, sizes = [], [], []
            for _ in range(3):
                def save():
                    payload = {name: tensor.detach().cpu().clone() for name, tensor in state.items()}
                    stream = io.BytesIO()
                    torch.save(payload, stream)
                    return stream.getvalue()
                binary, elapsed = _timed(save, device)
                saves.append(elapsed)
                sizes.append(len(binary))
                restored, elapsed = _timed(lambda: torch.load(io.BytesIO(binary), map_location=device,
                                                              weights_only=True), device)
                restores.append(elapsed)
                continuation = model.answer(restored, batch.tokens)
                for name in ("values", "aggregate"):
                    if not torch.equal(expected[name], continuation[name]):
                        raise AssertionError("Serialized state changed continuation logits")
            memory = model.state_bytes(state)
            rows.append({"records": records, "batch_size": batch_size,
                         "timing_unit": "milliseconds per batch/request; not generated token",
                         "repetitions": repetitions,
                         "medians": {name: statistics.median(values) for name, values in measures.items()},
                         "raw_ms": measures, "save_ms": saves, "restore_ms": restores,
                         "serialized_bytes": sizes[0], **memory, "restore_logits_exact": True})
    return {"device": str(device), "dtype": "float32", "auxiliary_support_head_timed": False,
            "rows": rows, "scope": "packed records plus tokenized compound query; no LM decode claim"}
