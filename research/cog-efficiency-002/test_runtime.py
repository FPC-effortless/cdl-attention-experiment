"""Targeted regression tests; checkpoint qualification is run separately."""
from __future__ import annotations

import io
import unittest

import torch
from optimized_runtime import (
    VARIANTS, delta_one, make_variant, reference_model, scan_one,
)
from checks import _equal, storage_stats


class RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_single_token_recurrences_preserve_reference_arithmetic(self):
        generator = torch.Generator().manual_seed(7331)
        with torch.inference_mode():
            for batch in (1, 2):
                z = torch.randn(batch, 1, 64, generator=generator)
                a = torch.rand(batch, 1, 64, generator=generator)
                initial = torch.randn(batch, 64, generator=generator)
                for state in (None, initial):
                    self.assertTrue(_equal(reference_model.scan(z, a, state), scan_one(z, a, state)))
                k = torch.randn(batch, 1, 24, generator=generator)
                q = torch.randn(batch, 1, 24, generator=generator)
                v = torch.randn(batch, 1, 8, generator=generator)
                g = torch.rand(batch, 1, generator=generator)
                state = torch.randn(batch, 24, 8, generator=generator)
                self.assertTrue(_equal(reference_model.delta(k, v, q, g, state), delta_one(k, v, q, g, state)))

    def test_baseline_isolation_and_checkpoint_compatibility(self):
        torch.manual_seed(492)
        original = reference_model.Model(reference_model.Config(32, 12, vocab=73)).eval()
        original_types = tuple(type(layer.mix) for layer in original.layers)
        original_parameters = {key: value.clone() for key, value in original.state_dict().items()}
        for variant in VARIANTS:
            candidate = make_variant(original, variant)
            self.assertEqual(tuple(candidate.state_dict()), tuple(original.state_dict()))
            candidate.load_state_dict(original.state_dict(), strict=True)
            for (name, old), (new_name, new) in zip(original.named_parameters(), candidate.named_parameters()):
                self.assertEqual(name, new_name)
                self.assertTrue(torch.equal(old, new))
                self.assertNotEqual(old.data_ptr(), new.data_ptr())
        self.assertIs(type(original), reference_model.Model)
        self.assertEqual(original_types, tuple(type(layer.mix) for layer in original.layers))
        self.assertTrue(_equal(original_parameters, dict(original.state_dict())))

    def test_storage_parity_and_exact_restoration_across_boundaries(self):
        torch.manual_seed(319)
        original = reference_model.Model(reference_model.Config(32, 12, vocab=73)).eval()
        with torch.inference_mode():
            for batch in (1, 2):
                ids = torch.randint(0, 73, (batch, 273 + 9))
                for length in (7, 33, 65, 257, 273):
                    baseline_logits, baseline_state = original(ids[:, :length], carry=True)
                    before = storage_stats(baseline_state)
                    for variant in VARIANTS:
                        candidate = make_variant(original, variant)
                        logits, state = candidate(ids[:, :length], carry=True)
                        self.assertTrue(torch.equal(baseline_logits, logits))
                        self.assertTrue(_equal(baseline_state, state))
                        compact = storage_stats(state)
                        self.assertEqual(compact['logical_bytes'], compact['unique_storage_bytes'])
                        self.assertLessEqual(compact['unique_storage_bytes'], before['unique_storage_bytes'])
                        self.assertTrue(torch.equal(candidate(ids[:, :length]), baseline_logits))
                        current_baseline = baseline_state
                        buffer = io.BytesIO()
                        torch.save(state, buffer)
                        buffer.seek(0)
                        restored = torch.load(buffer, weights_only=True)
                        self.assertTrue(_equal(state, restored))
                        for offset in range(length, length + 8):
                            token = ids[:, offset:offset + 1]
                            expected, current_baseline = original(token, current_baseline, carry=True)
                            actual, state = candidate(token, state, carry=True)
                            resumed, restored = candidate(token, restored, carry=True)
                            self.assertTrue(torch.equal(actual, resumed))
                            self.assertTrue(_equal(state, restored))
                            self.assertLessEqual(float((expected - actual).abs().max()), 2e-4)
                            if variant in ('compact', 'recurrence'):
                                self.assertTrue(torch.equal(expected, actual))
                                self.assertTrue(_equal(current_baseline, state))
                            counted = storage_stats(state)
                            self.assertEqual(counted['logical_bytes'], counted['unique_storage_bytes'])

    def test_inference_guard_rejects_silent_gradient_detachment(self):
        original = reference_model.Model(reference_model.Config(32, 12, vocab=73)).eval()
        candidate = make_variant(original, 'combined')
        ids = torch.ones(1, 1, dtype=torch.long)
        with self.assertRaises(RuntimeError):
            candidate(ids)
        with torch.inference_mode(), torch.autocast('cpu', dtype=torch.bfloat16):
            with self.assertRaises(RuntimeError):
                candidate(ids)
        candidate.train()
        with torch.inference_mode():
            with self.assertRaises(RuntimeError):
                candidate(ids)
        with self.assertRaises(ValueError):
            make_variant(original, 'unknown')


if __name__ == '__main__':
    unittest.main()
