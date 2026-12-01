"""Falsifiers for state accounting and the inference equivalence gate."""
import tempfile
from types import SimpleNamespace
import unittest

import torch

from checks import check_model, compact_clone, storage_stats


class Accumulator(torch.nn.Module):
    """Small exact causal reference, independent of the COG implementation."""
    def __init__(self, forget_state=False):
        super().__init__()
        self.c = SimpleNamespace(vocab=17)
        self.forget_state = forget_state

    def forward(self, ids, state=None, carry=False):
        old = 0 if state is None or self.forget_state else state
        values = ids.cumsum(dim=1) + old
        logits = torch.stack((values, -values), dim=-1).float()
        new_state = values[:, -1:]
        return (logits, new_state) if carry else logits


class ChecksTests(unittest.TestCase):
    def test_counts_full_retained_storage_and_deduplicates_aliases(self):
        backing = torch.zeros(8, 16, dtype=torch.float32)
        view_a = backing[-1]
        view_b = backing[-2]
        independent = view_a.clone()
        stats = storage_stats({"a": view_a, "b": (view_b, independent), "position": 9})
        self.assertEqual(stats["logical_bytes"], 3 * 16 * 4)
        self.assertEqual(stats["unique_storage_bytes"], (8 * 16 + 16) * 4)
        self.assertEqual(stats["tensor_count"], 3)
        self.assertEqual(stats["unique_storage_count"], 2)

    def test_batch_one_contiguous_view_is_not_a_compaction(self):
        prompt_allocation = torch.zeros(1, 4102, 96)
        state = prompt_allocation[:, -6:].contiguous()
        stats = storage_stats(state)
        self.assertEqual(stats["logical_bytes"], 6 * 96 * 4)
        self.assertEqual(stats["unique_storage_bytes"], 4102 * 96 * 4)
        compact = compact_clone(state)
        self.assertTrue(torch.equal(state, compact))
        self.assertEqual(storage_stats(compact)["unique_storage_bytes"], stats["logical_bytes"])
        self.assertNotEqual(compact.untyped_storage().data_ptr(), state.untyped_storage().data_ptr())

    def test_equivalence_gate_accepts_exact_stateful_reference(self):
        ids = torch.arange(305).remainder(17).reshape(1, -1)
        with tempfile.TemporaryDirectory() as directory:
            report = check_model(Accumulator(), ids, directory)
        self.assertTrue(report["passed"], report)
        self.assertTrue(report["checks"]["serialization_resume"]["continued_logits_exact"])

    def test_equivalence_gate_rejects_deliberately_discarded_state(self):
        ids = torch.arange(305).remainder(17).reshape(1, -1)
        with tempfile.TemporaryDirectory() as directory:
            report = check_model(Accumulator(forget_state=True), ids, directory)
        self.assertFalse(report["passed"], report)
        self.assertFalse(report["checks"]["irregular_chunk_parity"]["passed"])
        self.assertFalse(report["checks"]["single_token_parity"]["passed"])
        self.assertGreater(report["checks"]["single_token_parity"]["max_abs_error"], 2e-4)


if __name__ == "__main__":
    unittest.main()
