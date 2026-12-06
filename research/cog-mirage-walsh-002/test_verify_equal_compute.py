"""Fabricated receipt-contract tests, never GPU training or quality evidence."""

from copy import deepcopy
from datetime import datetime, timedelta, timezone
import io
import json
import math
from pathlib import Path
import shutil
import tempfile
import unittest
import zipfile

import numpy as np
import torch

import models
import verify_equal_compute as verify


def write_json(path, value):
    path.write_text(verify.canonical(value) + "\n")


def save_tensor(path, value):
    torch.save(value, path)


def make_receipt(path, arm="walsh", seed=17):
    """Manufacture coherent metadata/tensors to test validation, not execution.

    Scores, timing and GPU metadata are invented here. The production verifier
    explicitly cannot establish their truth from internally consistent bytes.
    No fixture file is exported or treated as a scientific observation.
    """
    path.mkdir()
    config = verify.expected_config(arm, seed)
    environment = {"torch": "fabricated-test-torch", "numpy": "fabricated-test-numpy", "python": "fixture",
                   "platform": "explicit fabricated receipt fixture", "cuda_runtime": "fixture", "cudnn": 1,
                   "device": "cuda", "precision": "fp32", "tf32": False, "default_dtype": "torch.float32",
                   "autocast_enabled": False, "deterministic_algorithms": True, "threads": 2,
                   "gpu": {"name": "explicit fabricated GPU receipt", "capability": [1, 0], "total_memory_bytes": 1000000000,
                           "index": 0, "uuid": "fixture-uuid"}, "nvidia_driver_inventory": "fabricated fixture"}
    identity = {"schema": "cog-equal-time-identity-v1", "config": config, "dataset": deepcopy(verify.EXPECTED_DATA),
                "sources": verify.pinned_sources(), "environment": environment, "clock": "synchronized_perf_counter"}
    identity_sha = verify.digest(verify.canonical(identity).encode())
    position = verify.ORDER.index((arm, seed))
    started = datetime(2026, 12, 6, tzinfo=timezone.utc) + timedelta(seconds=position * 100)
    run = {"identity": identity, "identity_sha256": identity_sha, "order_position": position,
           "started_utc": started.isoformat(),
           "dataset_manifest": {**deepcopy(verify.EXPECTED_DATA), "schema": "cog-walsh002-data-v1", "test_accessed": False}}
    write_json(path / "run.json", run)
    generator = np.random.default_rng(seed + 100000)
    plan = generator.integers(0, verify.EXPECTED_SPLITS["train"]["bytes"] - 1024, (3, 32), dtype=np.int64)
    np.save(path / "consumed_starts.npy", plan, allow_pickle=False)
    count = verify.EXPECTED_SPLITS["validation"]["bytes"] - 1
    def score(bpb):
        return {"bpb": bpb, "targets": count, "total_nll": bpb * count * math.log(2)}
    initial = score(8.0)
    model = models.build_model(arm, seed, 17)
    model_state = model.state_dict()
    observations = []
    for i, budget in enumerate(verify.BUDGETS):
        step, actual = i + 1, (i + 1) * 20.0
        name = f"endpoint-{budget:g}s.pt"
        observation = {"budget_seconds": budget, "training_seconds": actual, "step": step,
                       "targets": step * 32 * 1024, "validation": score(3.6 - i * .2),
                       "overshoot_seconds": actual - budget, "last_update_seconds": 20.0,
                       "last_update_started_seconds": i * 20.0, "sample_sha256": verify.prefix_hash(plan, step),
                       "snapshot_file": name, "shared_step_with_previous_endpoint": False}
        save_tensor(path / name, {"schema": "cog-equal-time-snapshot-v1", "identity_sha256": identity_sha,
                                 "model": model_state, "observation": deepcopy(observation)})
        observation["snapshot_sha256"] = verify.file_hash(path / name)
        observations.append(observation)
    events = [{"event": "initial_validation", "step": 0, "training_seconds": 0.0, "validation": initial}]
    for i, observation in enumerate(observations):
        events.append({"event": "update", "step": i + 1, "training_started_seconds": i * 20.0,
                       "training_seconds": (i + 1) * 20.0, "update_seconds": 20.0,
                       "learning_rate": verify.independent_lr(i * 20.0), "loss_nats": 3.0, "gradient_norm": 1.0,
                       "targets": (i + 1) * 32 * 1024, "batch_starts_sha256": verify.prefix_hash(plan[i]),
                       "identity_sha256": identity_sha, "device": "cuda", "precision": "fp32", "parameter_dtype": "torch.float32"})
        events.append({"event": "endpoint", **observation})
    history = ("\n".join(verify.canonical(event) for event in events) + "\n").encode()
    (path / "metrics.jsonl").write_bytes(history)
    warmups = [{"updates": 2, "target_presentations": 65536, "optimizer_update_seconds": .5,
                "restored_exactly": True, "scientific_sampler_advanced": False, "at_step": 0,
                "at_training_seconds": 0.0, "resume_warmup": False}]
    sessions = [{"started_utc": (started + timedelta(seconds=1)).isoformat(),
                 "ended_utc": (started + timedelta(seconds=65)).isoformat(), "restored_step": 0,
                 "restored_training_seconds": 0.0, "resumed": False}]
    phases = {key: 1.0 for key in ("setup_seconds", "warmup_seconds", "evaluation_seconds", "checkpoint_seconds", "logging_seconds")}
    optimizer = torch.optim.AdamW(model.parameters(), lr=verify.independent_lr(40.0), betas=(.9, .95), weight_decay=.1).state_dict()
    unused = ({f"local.{head}.{part}" for head in ("keyhead", "valhead") for part in ("weight", "bias")}
              if arm == "transformer" else
              {f"payload_probe.{layer}.{part}" for layer in (0, 1) for part in ("weight", "bias")})
    for index, (name, parameter) in enumerate(model.named_parameters()):
        if name in unused:
            continue
        optimizer["state"][index] = {"step": torch.tensor(3.), "exp_avg": torch.zeros_like(parameter), "exp_avg_sq": torch.zeros_like(parameter)}
    checkpoint = {"schema": "cog-equal-time-checkpoint-v1", "identity_sha256": identity_sha,
                  "model": model_state, "optimizer": optimizer, "rng": {"torch": torch.get_rng_state(), "cuda": [torch.zeros(16, dtype=torch.uint8)]},
                  "sampler_state": generator.bit_generator.state, "sample_sha256": verify.prefix_hash(plan),
                  "step": 3, "training_seconds": 60.0, "last_update_started_seconds": 40.0, "last_update_seconds": 20.0,
                  "initial_validation": initial, "observations": observations, "phase_seconds": {**phases, "checkpoint_seconds": .5},
                  "warmups": warmups, "sessions": sessions, "peak_training_allocated_bytes": 1000000,
                  "trace_bytes": len(history), "trace_sha256": verify.digest(history)}
    save_tensor(path / "latest.pt", checkpoint)
    progress = {"step": 3, "training_seconds": 60.0, "latest_sha256": verify.file_hash(path / "latest.pt"),
                "phase_seconds": phases, "end_to_end_seconds": 70.0}
    write_json(path / "progress.json", progress)
    final = {"schema": "cog-equal-time-result-v1", "identity_sha256": identity_sha, "identity": identity,
             "status": "complete", "evidence_kind": "real_text", "arm": arm, "seed": seed,
             "config": config, "dataset": identity["dataset"], "sources": identity["sources"], "environment": environment,
             "step": 3, "targets": 3 * 32 * 1024, "training_seconds": 60.0, "initial_validation": initial,
             "observations": observations, "sample_sha256": verify.prefix_hash(plan),
             "sampler": {"seed": seed + 100000, "train_length": verify.EXPECTED_SPLITS["train"]["bytes"],
                         "algorithm": "numpy.default_rng.PCG64 integers", "sample_file": "consumed_starts.npy"},
             "sample_file_sha256": verify.file_hash(path / "consumed_starts.npy"), "phase_seconds": phases,
             "end_to_end_seconds": 70.0,
             "end_to_end_scope": "local calls through checkpoint creation; excludes external persistence callback and idle pauses",
             "warmups": warmups, "sessions": sessions, "resumed": False, "peak_training_allocated_bytes": 1000000,
             "parameters": models.parameter_breakdown(model), "test_accessed": False,
             "latest_checkpoint_sha256": progress["latest_sha256"], "metrics_sha256": verify.digest(history)}
    write_json(path / "final.json", final)
    return path


def rehash_checkpoint(path, checkpoint):
    save_tensor(path / "latest.pt", checkpoint)
    final = json.loads((path / "final.json").read_text())
    progress = json.loads((path / "progress.json").read_text())
    final["latest_checkpoint_sha256"] = progress["latest_sha256"] = verify.file_hash(path / "latest.pt")
    write_json(path / "final.json", final)
    write_json(path / "progress.json", progress)


class VerifyEqualComputeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.temporary = tempfile.TemporaryDirectory()
        cls.base = make_receipt(Path(cls.temporary.name) / "fabricated-receipt")
        cls.sources = verify.pinned_sources()

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def copy(self, directory):
        path = Path(directory) / "receipt"
        shutil.copytree(self.base, path)
        return path

    def test_valid_directory_and_zip_consistency_without_quality_replay(self):
        checked = verify.validate_receipt(self.base, self.sources)
        self.assertEqual(checked["verified_timed_updates"], 3)
        self.assertEqual(checked["verified_endpoint_snapshots"], 3)
        memory = io.BytesIO()
        with zipfile.ZipFile(memory, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name in verify.FILES:
                archive.write(self.base / name, name)
        zipped = verify.validate_receipt(memory.getvalue(), self.sources, "fabricated.zip")
        self.assertEqual(checked["result"], zipped["result"])
        self.assertEqual(checked["member_hashes"], zipped["member_hashes"])

    def test_wrong_sampler_and_corrupted_checkpoint_or_snapshot_rejected(self):
        for artifact, pattern in (("consumed_starts.npy", "saved sampler"), ("latest.pt", "Latest checkpoint file digest"),
                                  ("endpoint-30s.pt", "snapshot name/digest")):
            with self.subTest(artifact=artifact), tempfile.TemporaryDirectory() as directory:
                path = self.copy(directory)
                if artifact.endswith("npy"):
                    plan = np.load(path / artifact, allow_pickle=False)
                    plan[0, 0] ^= 1
                    np.save(path / artifact, plan, allow_pickle=False)
                else:
                    with (path / artifact).open("ab") as handle:
                        handle.write(b"corruption")
                with self.assertRaisesRegex(ValueError, pattern):
                    verify.validate_receipt(path, self.sources)

    def test_rehashed_wrong_source_or_corpus_rejected(self):
        for field in ("sources", "dataset"):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                path = self.copy(directory)
                run = json.loads((path / "run.json").read_text())
                if field == "sources":
                    run["identity"][field]["equal_compute_sha256"] = "0" * 64
                else:
                    run["identity"][field]["splits"]["train"]["sha256"] = "0" * 64
                run["identity_sha256"] = verify.digest(verify.canonical(run["identity"]).encode())
                write_json(path / "run.json", run)
                with self.assertRaisesRegex(ValueError, "source identity|corpus identity"):
                    verify.validate_receipt(path, self.sources)

    def test_rehashed_wrong_learning_rate_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.copy(directory)
            events = [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()]
            events[1]["learning_rate"] = .0003
            raw = ("\n".join(verify.canonical(event) for event in events) + "\n").encode()
            (path / "metrics.jsonl").write_bytes(raw)
            checkpoint = torch.load(path / "latest.pt", weights_only=True)
            checkpoint["trace_bytes"], checkpoint["trace_sha256"] = len(raw), verify.digest(raw)
            rehash_checkpoint(path, checkpoint)
            final = json.loads((path / "final.json").read_text())
            final["metrics_sha256"] = verify.digest(raw)
            write_json(path / "final.json", final)
            with self.assertRaisesRegex(ValueError, "independent time formula"):
                verify.validate_receipt(path, self.sources)

    def test_rehashed_nonfinite_or_wrong_model_keys_rejected(self):
        for variant, pattern in (("nonfinite", "nonfinite model tensor"), ("key", "model state keys")):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as directory:
                path = self.copy(directory)
                checkpoint = torch.load(path / "latest.pt", weights_only=True)
                key = next(k for k, tensor in checkpoint["model"].items() if tensor.is_floating_point())
                if variant == "nonfinite":
                    checkpoint["model"][key].flatten()[0] = float("inf")
                else:
                    checkpoint["model"].pop(key)
                rehash_checkpoint(path, checkpoint)
                with self.assertRaisesRegex(ValueError, pattern):
                    verify.validate_receipt(path, self.sources)

    def test_rehashed_missing_active_adamw_moments_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.copy(directory)
            checkpoint = torch.load(path / "latest.pt", weights_only=True)
            checkpoint["optimizer"]["state"].pop(next(iter(checkpoint["optimizer"]["state"])))
            rehash_checkpoint(path, checkpoint)
            with self.assertRaisesRegex(ValueError, "active-parameter state coverage"):
                verify.validate_receipt(path, self.sources)

    def test_skipped_first_crossing_and_extra_zip_member_rejected(self):
        result = json.loads((self.base / "final.json").read_text())
        plan = np.load(self.base / "consumed_starts.npy", allow_pickle=False)
        events = [json.loads(line) for line in (self.base / "metrics.jsonl").read_text().splitlines()]
        events[2], events[3] = events[3], events[2]
        raw = ("\n".join(verify.canonical(event) for event in events) + "\n").encode()
        with self.assertRaisesRegex(ValueError, "unrecorded endpoint"):
            verify._time_trace(raw, result, plan, result["identity_sha256"])
        memory = io.BytesIO()
        with zipfile.ZipFile(memory, "w") as archive:
            for name in verify.FILES:
                archive.write(self.base / name, name)
            archive.writestr("../unexpected", "not extracted")
        with self.assertRaisesRegex(ValueError, "unexpected, duplicate or incomplete"):
            verify.Receipt(memory.getvalue(), "fabricated-invalid.zip")

    def test_directory_cannot_silently_drop_extra_or_duplicate_bundles(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            extra = root / "unregistered-arm-17.zip"
            extra.write_bytes(b"not opened")
            with self.assertRaisesRegex(ValueError, "silently dropped"):
                verify.verify_panel(root)
            extra.unlink()
            (root / "native-17.zip").write_bytes(b"not opened")
            (root / "native-17").mkdir()
            with self.assertRaisesRegex(ValueError, "Missing or duplicated"):
                verify.verify_panel(root)

    def test_overlapping_fit_sessions_are_rejected(self):
        checked = [{"run_started_utc": "2026-12-06T00:00:00+00:00",
                    "result": {"sessions": [{"ended_utc": "2026-12-06T00:01:30+00:00"}]}},
                   {"run_started_utc": "2026-12-06T00:01:00+00:00",
                    "result": {"sessions": [{"ended_utc": "2026-12-06T00:02:00+00:00"}]}}]
        with self.assertRaisesRegex(ValueError, "intervals overlap"):
            verify._serial_order_check(checked)

    def test_complete_fabricated_panel_uses_actual_arrays_and_cpu_only_claim(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for arm, seed in verify.ORDER:
                make_receipt(root / f"{arm}-{seed}", arm, seed)
            result = verify.verify_panel(root)
            self.assertEqual(result["verified_fits"], 15)
            self.assertEqual(result["verified_endpoint_model_snapshots"], 45)
            self.assertFalse(result["training_execution_reproduced"])
            self.assertFalse(result["gpu_inference_replayed_by_this_verifier"])
            methods = result["analysis"]["paired_sampler_checks"]["methods"]
            self.assertTrue(all(row["method"].startswith("saved_sample_starts") for row in methods))
            payload = {"schema": "cog-equal-time-gpu-panel-v1", "runner_commit": verify.RUNNER_COMMIT,
                       "core_commit": verify.CORE_COMMIT, "protocol_sha256": verify.PROTOCOL_SHA256,
                       "runner_files": {"equal_compute.py": verify.RUNNER_SHA256},
                       "actual_order": [list(key) for key in verify.ORDER], "completed_fits": 15,
                       "expected_fits": 15, "failures": [], "results": [], "bundles": [],
                       "analysis": result["analysis"], "replays": []}
            outer_path = root / "fabricated-outer.zip"
            with zipfile.ZipFile(outer_path, "w") as outer:
                for arm, seed in verify.ORDER:
                    receipt = root / f"{arm}-{seed}"
                    final = json.loads((receipt / "final.json").read_text())
                    payload["results"].append(final)
                    memory = io.BytesIO()
                    with zipfile.ZipFile(memory, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as inner:
                        for name in verify.FILES:
                            inner.write(receipt / name, name)
                    blob = memory.getvalue()
                    outer.writestr(f"fits/{arm}-{seed}.zip", blob)
                    payload["bundles"].append({"arm": arm, "seed": seed, "bytes": len(blob), "sha256": verify.digest(blob)})
                    for observation in final["observations"]:
                        payload["replays"].append({"arm": arm, "seed": seed,
                            "budget_seconds": observation["budget_seconds"], "step": observation["step"],
                            "snapshot_sha256": observation["snapshot_sha256"], "validation": observation["validation"],
                            "recorded_bpb": observation["validation"]["bpb"], "absolute_bpb_difference": 0.0})
                payload["replay_summary"] = {"count": 45, "exact_count": 45, "max_absolute_bpb_difference": 0.0, "tolerance": 1e-6}
                outer.writestr("gpu_evidence.json", verify.canonical(payload))
                outer.writestr("README.txt", "Fabricated test fixture; no GPU training or quality evidence.\n")
            outer_result = verify.verify_panel(outer_path)
            self.assertTrue(outer_result["outer_gpu_evidence_cross_checked"])
            self.assertEqual(outer_result["analysis"], result["analysis"])
            self.assertEqual(outer_result["supplied_gpu_replay_evidence"]["exact_count"], 45)
            self.assertFalse(outer_result["supplied_gpu_replay_evidence"]["performed_by_this_cpu_verifier"])
            self.assertEqual(outer_result["input_sha256"], verify.file_hash(outer_path))


if __name__ == "__main__":
    unittest.main(verbosity=2)
