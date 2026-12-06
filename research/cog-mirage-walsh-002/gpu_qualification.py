"""Actual CUDA execution gates; random bytes are engineering fixtures only."""
import gc
import hashlib
import json
import math
import os
import platform
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from torch.nn import functional as F
from models import ARMS, build_model, parameter_breakdown
from runtime import compact_clone, storage_stats


def qualify():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; no CPU fallback")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    gen = torch.Generator().manual_seed(81731)
    tokens = torch.randint(0, 256, (2, 70), generator=gen).cuda()
    rows = []
    for arm in ARMS:
        model = build_model(arm, 17).cuda()
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        torch.cuda.synchronize()
        start = time.perf_counter()
        loss = F.cross_entropy(model(tokens[:, :-1]).flatten(0, 1), tokens[:, 1:].flatten())
        if not torch.isfinite(loss):
            raise FloatingPointError(arm)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        update_s = time.perf_counter() - start
        model.eval()
        with torch.inference_mode():
            complete = model(tokens[:, :-1])
            first, state = model(tokens[:, :37], carry=True)
            restored = compact_clone(state)
            rest, _ = model(tokens[:, 37:-1], restored, carry=True)
            chunked = torch.cat((first, rest), 1)
            torch.testing.assert_close(complete, chunked, atol=1e-6, rtol=1e-5)
            changed = tokens[:, :-1].clone()
            changed[:, 37:] = (changed[:, 37:] + 19) % 256
            changed_logits = model(changed)
            torch.testing.assert_close(complete[:, :37], changed_logits[:, :37], atol=1e-6, rtol=1e-5)
            raw_continuation, _ = model(tokens[:, 37:-1], state, carry=True)
            torch.testing.assert_close(raw_continuation, rest, atol=0, rtol=0)
            row = {"arm": arm, "parameters": parameter_breakdown(model), "finite_update": True,
                   "loss": loss.item(), "gradient_norm": float(norm), "update_seconds": update_s,
                   "continuation_max_abs": float((complete - chunked).abs().max()),
                   "causal": True, "compact_continuation_exact": True,
                   "raw_state": storage_stats(state), "compact_state": storage_stats(restored)}
            rows.append(row)
            print(json.dumps(row), flush=True)
        del model, optimizer, state, restored, loss, complete, chunked, first, rest, raw_continuation, changed_logits
        gc.collect()
        torch.cuda.empty_cache()
    timings = []
    for arm in ("native", "walsh", "combined_geo", "transformer"):
        model = build_model(arm, 17).cuda().train()
        x = torch.randint(0, 256, (32, 1025), generator=gen).cuda()
        samples = []
        peak = 0
        for rep in range(3):
            model.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start = time.perf_counter()
            loss = F.cross_entropy(model(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten())
            loss.backward()
            torch.cuda.synchronize()
            if rep:
                samples.append(time.perf_counter() - start)
            peak = max(peak, torch.cuda.max_memory_allocated())
        timings.append({"arm": arm, "batch": 32, "context": 1024,
                        "forward_backward_seconds": samples, "peak_allocated_bytes": peak,
                        "scope": "untrained forward/backward microbenchmark, excludes optimizer/data/evaluation"})
        del model, x, loss
        gc.collect()
        torch.cuda.empty_cache()
    return {"evidence_kind": "untrained_engineering", "torch": torch.__version__,
            "python": platform.python_version(), "gpu": torch.cuda.get_device_name(),
            "gpu_bytes": torch.cuda.get_device_properties(0).total_memory,
            "rows": rows, "all_passed": len(rows) == len(ARMS), "training_shape_timings": timings}


if __name__ == "__main__":
    result = qualify()
    path = Path(__file__).parent / "evidence" / "gpu_qualification.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps({"gpu_qualification": result}), flush=True)
