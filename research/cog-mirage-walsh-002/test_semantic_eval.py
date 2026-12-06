"""Engineering tests with explicit fake fixtures, never research benchmarks."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn

from models import build_model
from semantic_eval import evaluate_fixture, _serialize_restore


class DeterministicByteModel(nn.Module):
    """A fake transducer: after ':' emit 'A', after anything else emit LF."""
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, tokens, state=None, carry=False):
        self.calls.append(tokens.detach().cpu().clone())
        logits = torch.full((*tokens.shape, 256), -8.0, device=tokens.device)
        next_byte = torch.where(tokens.eq(ord(":")), ord("A"), ord("\n"))
        logits.scatter_(-1, next_byte[..., None], 8.0)
        count = 0 if state is None else state["count"]
        new_state = {"count": count + tokens.shape[1], "last": tokens[:, -1:].clone()}
        return (logits, new_state) if carry else logits


@dataclass
class ExampleState:
    payload: torch.Tensor
    phase: int
    epoch: int


class SemanticAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.path = Path(self.temporary.name) / "development.jsonl"

    def tearDown(self):
        self.temporary.cleanup()

    def fixture(self, rows):
        raw = ("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n").encode("utf-8")
        self.path.write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    def row(self, identifier="one", family="family", expected="A", **extra):
        return {"id": identifier, "family_id": family, "task": "engineering_only", "prompt": "value:", "expected": expected, **extra}

    def test_exact_rows_and_strict_families_are_distinct(self):
        checksum = self.fixture([self.row("a", "pair"), self.row("b", "pair", "B"), self.row("c", "single")])
        model = DeterministicByteModel().train()
        result = evaluate_fixture(model, self.path, checksum)
        self.assertTrue(model.training)
        self.assertEqual(result["summary"]["exact_rows"], 2)
        self.assertEqual(result["summary"]["strict_correct_families"], 1)
        self.assertEqual(result["summary"]["row_exact_accuracy"], 2 / 3)
        self.assertEqual(result["summary"]["strict_family_accuracy"], 1 / 2)
        self.assertIsNone(result["summary"]["chance_baseline"])
        for row in result["rows"]:
            self.assertEqual(row["prediction_hex"], b"A".hex())
            self.assertEqual(row["raw_generated_hex"], b"A\n".hex())
            self.assertTrue(row["stopped_on_declared_terminator"])
            self.assertTrue(row["restart"]["passed"])
        self.assertGreater(result["summary"]["inference_seconds_per_correct_family"], 0)
        # All calls contain only raw prompt bytes or the model's own A byte.
        # One-byte expected answers require no gold-prefix model call at all.
        for call in model.calls:
            self.assertTrue(all(byte in set(b"value:A") for byte in call.flatten().tolist()))
        self.assertFalse(any(bool(call.eq(ord("B")).any()) for call in model.calls))

    def test_zero_success_has_no_cost_ratio_and_no_answer_based_stopping(self):
        checksum = self.fixture([self.row(expected="not a model input", max_new_bytes=1)])
        result = evaluate_fixture(DeterministicByteModel(), self.path, checksum)
        self.assertEqual(result["rows"][0]["prediction_hex"], "41")
        self.assertFalse(result["rows"][0]["stopped_on_declared_terminator"])
        self.assertIsNone(result["summary"]["inference_seconds_per_correct_family"])
        self.assertEqual(result["rows"][0]["generated_bytes_including_terminator"], 1)

    def test_teacher_forced_prefix_is_separate_from_greedy(self):
        checksum = self.fixture([self.row(expected="ZX", max_new_bytes=4)])
        model = DeterministicByteModel()
        result = evaluate_fixture(model, self.path, checksum)
        self.assertEqual(result["rows"][0]["prediction_hex"], b"A".hex())
        self.assertEqual(model.calls[-1].tolist(), [[ord("Z")]])
        self.assertFalse(any(bool(call.eq(ord("Z")).any()) for call in model.calls[:-1]))
        self.assertFalse(any(bool(call.eq(ord("X")).any()) for call in model.calls))
        self.assertEqual(result["rows"][0]["answer_target_bytes"], 2)
        self.assertGreater(result["rows"][0]["answer_nll_sum_nats"], 0)

    def test_checksum_and_protected_split_rejected_before_model_use(self):
        checksum = self.fixture([self.row()])
        model = DeterministicByteModel()
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            evaluate_fixture(model, self.path, "0" * 64)
        self.assertEqual(model.calls, [])
        checksum = self.fixture([self.row(split="TEST")])
        with self.assertRaisesRegex(ValueError, "development fixtures only"):
            evaluate_fixture(model, self.path, checksum)
        self.assertEqual(model.calls, [])

    def test_duplicate_ids_and_truncation_are_rejected(self):
        checksum = self.fixture([self.row(), self.row()])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            evaluate_fixture(DeterministicByteModel(), self.path, checksum)
        checksum = self.fixture([self.row()])
        with self.assertRaisesRegex(ValueError, "silent truncation"):
            evaluate_fixture(DeterministicByteModel(), self.path, checksum, max_context=2)

    def test_utf8_and_only_declared_terminator_removed(self):
        row = self.row(expected="A\n", max_new_bytes=2)
        row["prompt"] = "café:"
        checksum = self.fixture([row])
        result = evaluate_fixture(DeterministicByteModel(), self.path, checksum, stop_bytes=b"")
        self.assertTrue(result["rows"][0]["exact_match"])
        self.assertEqual(result["rows"][0]["prompt_bytes"], len("café:".encode("utf-8")))
        self.assertFalse(result["rows"][0]["stopped_on_declared_terminator"])

    def test_serialization_preserves_dataclass_metadata_and_compacts_views(self):
        original = ExampleState(torch.arange(100)[3:7], phase=13, epoch=2)
        restored, size = _serialize_restore(original)
        self.assertEqual((restored.phase, restored.epoch), (13, 2))
        torch.testing.assert_close(original.payload, restored.payload)
        self.assertEqual(restored.payload.untyped_storage().nbytes(), 4 * original.payload.element_size())
        self.assertGreater(size, 0)

    def test_actual_native_and_combined_models_finite_and_restore(self):
        row = self.row(expected="ok", max_new_bytes=2)
        row["prompt"] = "The owner changed the setting. Current value:"
        checksum = self.fixture([row])
        for arm in ("native", "combined_geo"):
            with self.subTest(arm=arm):
                model = build_model(arm, seed=17).eval()
                result = evaluate_fixture(model, self.path, checksum)
                self.assertTrue(result["rows"][0]["restart"]["passed"])
                self.assertTrue(torch.isfinite(torch.tensor(result["rows"][0]["answer_nll_sum_nats"])))
                self.assertEqual(result["scope"].split(";")[0], "Raw-text development adapter")


if __name__ == "__main__":
    unittest.main(verbosity=2)
