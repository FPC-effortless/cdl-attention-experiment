"""Adversarial admission/accounting tests; fixtures are not research evidence."""

from __future__ import annotations

import contextlib
import copy
from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest import mock

import torch
from torch import nn

import analyze
import train
from data import make_batch


def digest(text):
    return hashlib.sha256(str(text).encode()).hexdigest()


def panel_fixture(seed, panel):
    return {
        "families": 256, "views_per_family": 5,
        "complete_families": 0, "base_exact": 0,
        "individual_correct": 0, "individual_total": 2560,
        "aggregate_correct": 0, "aggregate_total": 1280,
        "support_pair_correct_base": 0,
        "family_success": [False] * 256, "base_success": [False] * 256,
        "input_sha256": digest((seed, panel)),
    }


def receipt_fixture(family, fraction, seed, checkpoint_sha):
    """Structurally valid accounting fixture; deliberately no accuracy claim."""
    label_count = int(86400 * fraction)
    state_per_item = {"cog": 640, "delta": 512, "gru": 128, "attention": 640}[family]
    timing_rows = []
    for records in (8, 16):
        for batch in (1, 32):
            byte_count = state_per_item * batch * (records // 8 if family == "attention" else 1)
            raw = {"prefill_ms": [1.0] * 15, "query_answer_ms": [1.0] * 15,
                   "whole_request_ms": [2.0] * 15}
            timing_rows.append({
                "records": records, "batch_size": batch, "repetitions": 15,
                "timing_unit": "milliseconds per batch/request; not generated token",
                "raw_ms": raw, "medians": {k: v[0] for k, v in raw.items()},
                "save_ms": [0.1] * 3, "restore_ms": [0.2] * 3,
                "serialized_bytes": byte_count + 1024,
                "logical_bytes": byte_count, "backing_bytes": byte_count,
                "restore_logits_exact": True,
            })
    auxiliary = 1584 if family == "gru" else 0
    return {
        "study": "COG-QUERY-SUPERVISION-021", "family": family,
        "label_fraction": fraction, "seed": seed, "steps": 2700,
        "completed_steps": 2700, "batch_size": 32, "parameters": 24000,
        "history_exposures": 86400, "packed_record_presentations": 691200,
        "query_token_presentations": 86400 * 8,
        "supplied_label_episodes": label_count, "supplied_contributor_targets": 2 * label_count,
        "engineering_only": False, "status": "completed", "replay_exact": True,
        "environment": {"device": "cuda:0", "gpu": "Tesla T4", "torch": "2.10.0",
                        "numpy": "2.0.0", "precision": "float32", "tf32": False,
                        "deterministic": True},
        "source": {"fixture.py": digest("contract fixture, not a scientific run")},
        "training_data_sha256": digest(("training", seed)),
        "supervision_mask_sha256": digest(("mask", seed, fraction)),
        "initial_state_sha256": digest(("initial", family, seed)),
        "checkpoint_sha256": checkpoint_sha,
        "evaluation": {panel: panel_fixture(seed, panel) for panel in analyze.PANELS},
        "training_compute_seconds": 1.0, "training_wall_seconds": 2.0,
        "elapsed_seconds": 3.0, "peak_allocated_bytes": 100000,
        "auxiliary_only_parameters": auxiliary,
        "inference_active_parameters": 24000 - auxiliary,
        "parameter_matching_basis": "all trainable parameters including auxiliary heads",
        "support_kind": "auxiliary_gru_head" if family == "gru" else "native_address_scores",
        "timing": {"device": "cuda:0", "dtype": "float32",
                   "auxiliary_support_head_timed": False, "rows": timing_rows,
                   "scope": "packed records plus tokenized compound query; no LM decode claim"},
        "optimizer": "AdamW", "lr": 0.003, "weight_decay": 0.01,
        "clip_norm": 1.0, "clipped_updates": 0,
    }


class ReceiptContracts(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="query021_receipt_tests_")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.paths = []
        for family in analyze.FAMILIES:
            for fraction in analyze.FRACTIONS:
                for seed in analyze.SEEDS:
                    directory = self.root / f"{family}_{fraction}_{seed}"
                    directory.mkdir()
                    checkpoint = directory / "terminal.pt"
                    # The analyzer checks custody, not deserialization.  This
                    # fixture is explicitly not a claimed scientific checkpoint.
                    torch.save({"fixture_only": True, "tensor": torch.tensor([seed])}, checkpoint)
                    row = receipt_fixture(family, fraction, seed,
                                          hashlib.sha256(checkpoint.read_bytes()).hexdigest())
                    path = directory / "result.json"
                    path.write_text(json.dumps(row))
                    self.paths.append(path)

    def reject_mutation(self, mutation):
        path = self.paths[0]
        original = path.read_text()
        row = json.loads(original)
        mutation(row)
        # Permit invalid JSON numeric extensions here to exercise a hostile or
        # damaged receipt; the production writer correctly rejects them.
        path.write_text(json.dumps(row, allow_nan=True))
        try:
            with self.assertRaises(ValueError):
                analyze.load_results([self.root])
        finally:
            path.write_text(original)

    def test_complete_structural_fixture_and_incomplete_matrix(self):
        self.assertEqual(len(analyze.load_results([self.root])), 36)
        self.paths[0].unlink()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            analyze.load_results([self.root])

    def test_duplicate_identity_and_checkpoint_tampering(self):
        duplicate = self.root / "duplicate"
        duplicate.mkdir()
        (duplicate / "result.json").write_bytes(self.paths[0].read_bytes())
        (duplicate / "terminal.pt").write_bytes((self.paths[0].parent / "terminal.pt").read_bytes())
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            analyze.load_results([self.root])
        (duplicate / "result.json").unlink()
        (self.paths[0].parent / "terminal.pt").write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "custody|hash"):
            analyze.load_results([self.root])

    def test_engineering_interruption_and_unverified_replay_never_count(self):
        mutations = (
            lambda r: r.update(engineering_only=True),
            lambda r: r.pop("engineering_only"),
            lambda r: r.update(status="engineering_complete"),
            lambda r: r.update(status="budget_interrupted"),
            lambda r: r.update(replay_exact=False),
            lambda r: r.update(replay_exact="false"),
            lambda r: r["environment"].update(gpu=""),
            lambda r: r["environment"].update(device="cpu"),
        )
        for index, mutation in enumerate(mutations):
            with self.subTest(case=index):
                self.reject_mutation(mutation)

    def test_frozen_recipe_and_supervision_exposure(self):
        fields = {"steps": 2699, "completed_steps": 2699, "batch_size": 64,
                  "history_exposures": 86399, "packed_record_presentations": 1,
                  "supplied_label_episodes": 1, "supplied_contributor_targets": 1}
        for field, value in fields.items():
            with self.subTest(field=field):
                self.reject_mutation(lambda r, f=field, v=value: r.update({f: v}))

    def test_missing_or_unexpected_panel(self):
        self.reject_mutation(lambda r: r["evaluation"].pop("8_test_seen"))
        self.reject_mutation(lambda r: r["evaluation"].update(extra=panel_fixture(1, "extra")))

    def test_panel_dimensions_booleans_denominators_and_counts(self):
        changes = (
            {"families": 255}, {"views_per_family": 4},
            {"family_success": [False] * 255}, {"base_success": [0] * 256},
            {"complete_families": 1}, {"base_exact": True},
            {"individual_total": 2559}, {"aggregate_total": 1279},
            {"individual_correct": -1}, {"aggregate_correct": 1281},
            {"support_pair_correct_base": 257}, {"input_sha256": "invalid"},
            {"family_success": [True] * 256, "complete_families": 256},
            {"family_success": [True] * 256, "base_success": [True] * 256,
             "complete_families": 256, "base_exact": 256, "individual_correct": 0},
            {"individual_correct": 2560},  # impossible when no family succeeds
        )
        for index, change in enumerate(changes):
            with self.subTest(case=index):
                self.reject_mutation(lambda r, c=change: r["evaluation"]["8_test_seen"].update(c))

    def test_top_level_numeric_validity(self):
        for field in ("training_compute_seconds", "training_wall_seconds", "elapsed_seconds"):
            for value in (0, -1, float("nan"), float("inf"), "1", True):
                with self.subTest(field=field, value=value):
                    self.reject_mutation(lambda r, f=field, v=value: r.update({f: v}))
        self.reject_mutation(lambda r: r.update(parameters=0))
        self.reject_mutation(lambda r: r.update(parameters=25000))

    def test_pairing_identity_is_required(self):
        for field in ("training_data_sha256", "supervision_mask_sha256", "initial_state_sha256"):
            with self.subTest(field=field):
                self.reject_mutation(lambda r, f=field: r.update({f: digest("changed")}))
        self.reject_mutation(lambda r: r["source"].update({"other.py": digest("changed")}))
        self.reject_mutation(lambda r: r["evaluation"]["8_test_seen"].update(input_sha256=digest("changed")))


class TrainingContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_cli_rejects_cpu_science_and_shortened_scientific_budget(self):
        with tempfile.TemporaryDirectory(prefix="query021_cli_tests_") as folder:
            cases = (
                ["--device", "cpu"],
                ["--device", "cuda:0", "--steps", "8"],
                ["--device", "cuda:0", "--batch-size", "1"],
                ["--device", "cuda:0", "--eval-families", "8"],
                ["--engineering", "--device", "cpu", "--steps", "9", "--eval-families", "1"],
                ["--engineering", "--device", "cpu", "--steps", "1", "--eval-families", "9"],
                ["--engineering", "--device", "cpu", "--steps", "1", "--eval-families", "1", "--matrix"],
                ["--budget-seconds", "nan"], ["--budget-seconds", "0"],
            )
            for args in cases:
                with self.subTest(args=args), mock.patch.object(train, "run_fit") as run:
                    with mock.patch("sys.argv", ["train.py", "--output", folder, *args]), contextlib.redirect_stderr(io.StringIO()):
                        with self.assertRaises(SystemExit) as raised:
                            train.main()
                    self.assertEqual(raised.exception.code, 2)
                    run.assert_not_called()

    def test_gold_metadata_never_enters_forward_arguments(self):
        batch = make_batch(12001, 0, 4, 8, "train", 1.0)

        class RecordingModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.value_logits = nn.Parameter(torch.zeros(2, 8))
                self.aggregate_logits = nn.Parameter(torch.zeros(8))
                self.support_logits = nn.Parameter(torch.zeros(2, 8))
                self.calls = []

            def forward(self, k, v, tokens):
                self.calls.append((k, v, tokens))
                return {"values": self.value_logits.expand(k.shape[0], -1, -1),
                        "aggregate": self.aggregate_logits.expand(k.shape[0], -1),
                        "support": self.support_logits.expand(k.shape[0], -1, -1)}

        model = RecordingModel()
        train.loss_for(model, batch)
        altered = replace(batch, values=(batch.values + 1) % 8,
                          contributors=batch.contributors.flip(-1),
                          label_mask=~batch.label_mask)
        train.loss_for(model, altered)
        self.assertEqual(len(model.calls), 2)
        for call in model.calls:
            self.assertIs(call[0], batch.k)
            self.assertIs(call[1], batch.v)
            self.assertIs(call[2], batch.tokens)
        # Invalid absent auxiliary labels must never be inspected for loss.
        no_labels = replace(batch, contributors=torch.full_like(batch.contributors, 999),
                            label_mask=torch.zeros_like(batch.label_mask))
        loss, parts = train.loss_for(model, no_labels)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(float(parts["auxiliary"]), 0.0)

    def test_checkpoint_roundtrip_uses_weights_only_safe_metadata(self):
        train.configure(12001, "cpu")
        model = train.model_for("cog", 12001, "cpu")
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
        batch = make_batch(12001, 0, 4, 8, "train", 1.0)
        # Exactly one engineering gradient update populates optimizer state.
        train.update(model, optimizer, batch)
        metadata = {"engineering_only": True, "environment": train.environment("cpu")}
        with tempfile.TemporaryDirectory(prefix="query021_checkpoint_tests_") as folder:
            path = Path(folder) / "checkpoint.pt"
            expected_sha = train.save_checkpoint(path, model, optimizer, metadata)
            self.assertEqual(expected_sha, hashlib.sha256(path.read_bytes()).hexdigest())
            payload = torch.load(path, map_location="cpu", weights_only=True)
            self.assertIs(type(payload["metadata"]["environment"]["torch"]), str)
            self.assertIs(type(payload["metadata"]["environment"]["numpy"]), str)
            restored = train.model_for("cog", 12001, "cpu")
            restored.load_state_dict(payload["model"])
            restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=0.003)
            restored_optimizer.load_state_dict(payload["optimizer"])
            self.assertEqual(train.tensor_digest(restored.state_dict()), train.tensor_digest(model.state_dict()))
            self.assertTrue(restored_optimizer.state)
            with torch.no_grad():
                before = model(batch.k, batch.v, batch.tokens)
                after = restored(batch.k, batch.v, batch.tokens)
            for name in before:
                torch.testing.assert_close(before[name], after[name], rtol=0, atol=0)

    def test_nonfinite_loss_stops_before_optimizer_step(self):
        model = train.model_for("cog", 12001, "cpu")
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
        batch = make_batch(12001, 0, 2, 8, "train", 0.0)
        with torch.no_grad():
            model.read.weight.fill_(float("nan"))
        with mock.patch.object(optimizer, "step", wraps=optimizer.step) as step:
            with self.assertRaises(FloatingPointError):
                train.update(model, optimizer, batch)
            step.assert_not_called()

    def test_expired_budget_records_interruption_without_scoring(self):
        with tempfile.TemporaryDirectory(prefix="query021_budget_tests_") as folder:
            args = SimpleNamespace(output=Path(folder), device="cpu", steps=8,
                                   batch_size=32, engineering=True, eval_families=1)
            with mock.patch.object(train, "evaluate") as evaluate, mock.patch.object(train, "update") as update:
                with self.assertRaises(TimeoutError):
                    train.run_fit("cog", 0.05, 10007, args, time.monotonic() - 1)
                evaluate.assert_not_called()
                update.assert_not_called()
            result_path = next(Path(folder).rglob("result.json"))
            row = json.loads(result_path.read_text())
            self.assertEqual(row["status"], "budget_interrupted")
            self.assertEqual(row["completed_steps"], 0)
            self.assertNotIn("evaluation", row)
            self.assertFalse((result_path.parent / "terminal.pt").exists())
            self.assertTrue((result_path.parent / "interrupted.pt").is_file())
            with self.assertRaises(ValueError):
                analyze.load_results([folder])

    def test_atomic_json_writer_rejects_nonfinite_numbers(self):
        with tempfile.TemporaryDirectory(prefix="query021_json_tests_") as folder:
            path = Path(folder) / "result.json"
            for invalid in (float("nan"), float("inf")):
                with self.subTest(value=invalid), self.assertRaises(ValueError):
                    train.write_json(path, {"value": invalid})
                self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
