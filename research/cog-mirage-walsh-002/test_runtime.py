"""Meaningful runtime invariants and reproducible untrained CPU profiles."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import unittest

import numpy as np
import torch

from models import ARMS, BusState, build_model, parameter_breakdown
from runtime import benchmark_model, compact_clone, storage_stats


@dataclass(frozen=True)
class NestedFixture:
    state: object
    phase: int
    epoch: int


class RuntimeTests(unittest.TestCase):
    def test_backing_storage_and_aliases(self):
        base = torch.arange(128, dtype=torch.float32)
        view = base[4:8]
        nested = {"list": [view], "tuple": (view,), "meta": 7}
        observed = storage_stats(nested)
        self.assertEqual(observed["logical_bytes"], 32)
        self.assertEqual(observed["backing_storage_bytes"], 512)
        self.assertEqual(observed["tensor_count"], 2)
        self.assertEqual(observed["unique_tensor_count"], 1)
        self.assertEqual(observed["storage_count"], 1)
        cloned = compact_clone(nested)
        self.assertEqual(storage_stats(cloned)["backing_storage_bytes"], 32)
        cloned["list"][0][0] = -4
        self.assertEqual(float(view[0]), 4)
        self.assertEqual(float(cloned["tuple"][0][0]), 4)

    def test_frozen_dataclass_metadata_detach_and_contiguity(self):
        tensor = torch.randn(4, 5, requires_grad=True).T
        state = NestedFixture([tensor, {"flag": True, "empty": None}], phase=13, epoch=9)
        cloned = compact_clone(state)
        self.assertIsInstance(cloned, NestedFixture)
        self.assertEqual((cloned.phase, cloned.epoch), (13, 9))
        self.assertTrue(cloned.state[0].is_contiguous())
        self.assertFalse(cloned.state[0].requires_grad)
        torch.testing.assert_close(cloned.state[0], tensor)
        self.assertNotEqual(cloned.state[0].data_ptr(), tensor.data_ptr())

    def test_actual_bus_state_preserves_partial_block(self):
        model = build_model("combined_geo", seed=17).eval()
        with torch.inference_mode():
            _, state = model(torch.arange(37)[None], carry=True)
            bus = state["bus"]
            self.assertIsInstance(bus, BusState)
            self.assertEqual(bus.phase, 5)
            compact = compact_clone(state)
            self.assertEqual((compact["bus"].phase, compact["bus"].epoch), (bus.phase, bus.epoch))
            suffix = torch.arange(41, 78)[None]
            raw_logits, raw_state = model(suffix, state, carry=True)
            compact_logits, compact_state = model(suffix, compact, carry=True)
            torch.testing.assert_close(raw_logits, compact_logits, atol=0, rtol=0)
            self.assertEqual(raw_state["bus"].phase, compact_state["bus"].phase)
            self.assertEqual(raw_state["bus"].epoch, compact_state["bus"].epoch)

    def test_benchmark_reports_phases_and_restores_training_mode(self):
        model = build_model("walsh", seed=17).train()
        result = benchmark_model(model, np.arange(80, dtype=np.uint8), "cpu", contexts=(33,), repeats=1, decode_tokens=3)
        self.assertTrue(model.training)
        row = result["contexts"][0]
        self.assertTrue(row["parity"]["passed"])
        self.assertGreater(row["prefill_raw_state"]["backing_storage_bytes"], row["prefill_raw_state"]["logical_bytes"])
        self.assertEqual(row["prefill_compact_state"]["backing_storage_bytes"], row["prefill_compact_state"]["logical_bytes"])
        for metric in ("prefill_raw_ms", "compact_clone_ms", "decode_raw_ms_per_token", "decode_compact_ms_per_token"):
            self.assertEqual(len(row[metric + "_samples"]), 1)
            self.assertGreater(row[metric + "_median"], 0)
        for values in row["cuda_phase_memory_samples"].values():
            self.assertEqual(values, [None])

    def test_invalid_benchmark_input_is_rejected(self):
        model = build_model("native", seed=17)
        with self.assertRaises(ValueError):
            benchmark_model(model, np.arange(10, dtype=np.uint8), "cpu")
        with self.assertRaises(ValueError):
            benchmark_model(model, np.zeros(1080, dtype=np.float32), "cpu")


def _source_hashes():
    here = Path(__file__).resolve().parent
    paths = [here / name for name in ("runtime.py", "test_runtime.py", "models.py")]
    paths += [here.parent / "cog-geo-fusion/cog_geo_fusion_002" / name for name in ("model.py", "fusion.py")]
    return {str(path.relative_to(here.parent.parent)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def _hardware():
    cpu_model = None
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    return {"platform": platform.platform(), "machine": platform.machine(), "cpu_model": cpu_model, "logical_cpus": os.cpu_count(), "affinity_cpu_ids": affinity, "torch": torch.__version__, "python": sys.version, "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(), "cuda_available": torch.cuda.is_available()}


def profile_cpu(output: Path, repeats: int = 3):
    # This stream is an engineering fixture, never a language training corpus.
    rng = np.random.default_rng(892741)
    fixture = rng.integers(0, 256, size=1040, dtype=np.uint8)
    record = {
        "scope": "Untrained models; fixed random-byte engineering fixture; CPU runtime and state storage only, no intelligence or trained-quality evidence",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "fixture_seed": 892741,
        "fixture_sha256": hashlib.sha256(fixture.tobytes()).hexdigest(),
        "model_seed": 17,
        "hardware": _hardware(),
        "source_sha256": _source_hashes(),
        "arms": {},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    for arm in ARMS:
        model = build_model(arm, seed=17).eval()
        record["arms"][arm] = {"parameters": parameter_breakdown(model), "runtime": benchmark_model(model, fixture, "cpu", repeats=repeats)}
        # Preserve every completed arm before continuing the profile.
        output.write_text(json.dumps(record, indent=2) + "\n")
        print(json.dumps({"arm": arm, "context_1024": {k: record["arms"][arm]["runtime"]["contexts"][-1][k] for k in ("prefill_raw_ms_median", "decode_raw_ms_per_token_median", "decode_compact_ms_per_token_median", "compact_clone_ms_median")}}), flush=True)
        del model
    record["source_sha256_after_run"] = _source_hashes()
    record["sources_unchanged_during_profile"] = record["source_sha256"] == record["source_sha256_after_run"]
    if not record["sources_unchanged_during_profile"]:
        raise RuntimeError("Source files changed during profiling; repeat on a pinned snapshot")
    record["completed_utc"] = datetime.now(timezone.utc).isoformat()
    output.write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile-cpu", action="store_true")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "evidence/runtime_cpu.json")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    options = parser.parse_args()
    if options.threads < 1 or options.repeats < 1:
        parser.error("threads and repeats must be positive")
    torch.set_num_threads(options.threads)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(RuntimeTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
    if options.profile_cpu:
        profile_cpu(options.output, options.repeats)
