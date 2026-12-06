"""Operational adapter parity and isolation checks; no checkpoint fitting."""
from __future__ import annotations

import unittest

import torch

from repair_model import apply_repair
from models import make_model
from payload_transfer import decode_messages, trace_model


class RepairModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.model = make_model("cog", 10007, 27).eval()
        generator = torch.Generator().manual_seed(230613)
        self.k = torch.randint(16, (3, 16), generator=generator)
        self.v = torch.randint(8, (3, 16), generator=generator)
        self.q = torch.randint(1, 27, (3, 12), generator=generator)

    def test_head_update_changes_only_head_and_leaves_original_unchanged(self):
        saved = {name: value.clone() for name, value in self.model.state_dict().items()}
        delta = torch.arange(16 * 33, dtype=torch.float64).reshape(16, 33) * 1e-5
        repaired = apply_repair(self.model, delta)
        for name, value in self.model.state_dict().items():
            self.assertTrue(torch.equal(value, saved[name]), name)
        for name, value in repaired.state_dict().items():
            if name not in ("read.weight", "read.bias"):
                self.assertTrue(torch.equal(value, saved[name]), name)
            self.assertNotEqual(value.data_ptr(), self.model.state_dict()[name].data_ptr(), name)
        self.assertTrue(torch.equal(repaired.read.weight, (saved["read.weight"].double() + delta[:, :32]).float()))
        self.assertTrue(torch.equal(repaired.read.bias, (saved["read.bias"].double() + delta[:, 32]).float()))

    @torch.inference_mode()
    def test_zero_and_none_updates_preserve_original_logits(self):
        expected = self.model(self.k, self.v, self.q)
        for delta in (None, torch.zeros(16, 33, dtype=torch.float64)):
            actual = apply_repair(self.model, delta)(self.k, self.v, self.q)
            for name in ("values", "aggregate", "support"):
                self.assertTrue(torch.equal(actual[name], expected[name]), name)

    @torch.inference_mode()
    def test_matrix_only_matches_offline_trace_and_preserves_all_weights(self):
        trace = trace_model(self.model, self.k, self.v, self.q)
        expected = decode_messages(self.model, trace, trace["before_query_message"])
        repaired = apply_repair(self.model, matrix_only=True)
        actual = repaired(self.k, self.v, self.q)
        for name, value in repaired.state_dict().items():
            self.assertTrue(torch.equal(value, self.model.state_dict()[name]), name)
        self.assertTrue(torch.equal(expected["value_logits"], actual["values"]))
        self.assertTrue(torch.equal(expected["aggregate_logits"], actual["aggregate"]))
        self.assertTrue(torch.equal(trace["support_scores"], actual["support"]))

    @torch.inference_mode()
    def test_head_and_matrix_only_combination_uses_same_features(self):
        trace = trace_model(self.model, self.k, self.v, self.q)
        features = decode_messages(self.model, trace, trace["before_query_message"])["features"]
        delta = torch.full((16, 33), 0.001, dtype=torch.float64)
        repaired = apply_repair(self.model, delta, matrix_only=True)
        expected = repaired.read(features).reshape(-1, 2, 8)
        actual = repaired(self.k, self.v, self.q)["values"]
        self.assertTrue(torch.equal(expected, actual))

    @torch.inference_mode()
    def test_original_prefix_state_not_mutated_and_continues(self):
        repaired = apply_repair(self.model, matrix_only=True)
        prefix = repaired.encode_prefix(self.k[:, :8], self.v[:, :8])
        saved = {name: value.clone() for name, value in prefix.items()}
        repaired.answer(prefix, self.q)
        for name in prefix:
            self.assertTrue(torch.equal(prefix[name], saved[name]))
        continued = repaired.encode_prefix(self.k[:, 8:], self.v[:, 8:], prefix)
        complete = repaired.encode_prefix(self.k, self.v)
        for name in continued:
            self.assertTrue(torch.equal(continued[name], complete[name]))

    def test_invalid_delta_rejected(self):
        for delta in (torch.zeros(16, 32), torch.full((16, 33), float("nan")), torch.zeros(16, 33, dtype=torch.long)):
            with self.assertRaises(ValueError):
                apply_repair(self.model, delta)


if __name__ == "__main__":
    unittest.main(verbosity=2)
