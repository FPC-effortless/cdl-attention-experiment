"""Reproducible engineering tests; no checkpoints, fit, or dataset TEST access.

Run from the repository root:
    python -m unittest discover -s research/cog-exact-payload-transfer-023 \
        -p test_payload_transfer.py -v
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest

import torch
from torch.nn import functional as F

from payload_transfer import decode_messages, exact_transfer, residual_reconstruction, trace_model


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "cog-query-supervision-021" / "models.py"
SPEC = importlib.util.spec_from_file_location("frozen_021_payload_test_models", SOURCE)
old = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(old)


def dense_reference(keys, values, betas, reads, initial):
    """Independent explicit transition matrices, in forward chronological order."""
    memory = initial.clone()
    identity = torch.eye(keys.shape[-1], dtype=keys.dtype, device=keys.device)[None]
    residuals = []
    for i in range(keys.shape[1]):
        key = keys[:, i]
        beta = betas[:, i]
        residuals.append(values[:, i] - torch.bmm(key[:, None, :], memory).squeeze(1))
        transition = identity - beta[:, None, :] * torch.bmm(key[:, :, None], key[:, None, :])
        memory = torch.bmm(transition, memory) + torch.bmm(
            (beta * key)[:, :, None], values[:, i, None, :]
        )
    return torch.bmm(reads, memory), torch.stack(residuals, dim=1)


def random_inputs(n, seed=93211):
    generator = torch.Generator().manual_seed(seed)
    k = torch.randint(0, 16, (7, n), generator=generator)
    v = torch.randint(0, 8, (7, n), generator=generator)
    q = torch.randint(1, 27, (7, 19), generator=generator)
    q[0, -4:] = 0
    return k, v, q


class PayloadTransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_native_forward_bitwise_parity_three_seeds(self):
        for seed in (10007, 10009, 10037):
            model = old.make_model("cog", seed, 27).eval()
            for n in (8, 16):
                with self.subTest(seed=seed, records=n), torch.inference_mode():
                    k, v, q = random_inputs(n)
                    reference = model(k, v, q)
                    trace = trace_model(model, k, v, q)
                    self.assertTrue(torch.equal(reference["values"], trace["value_logits"]))
                    self.assertTrue(torch.equal(reference["aggregate"], trace["aggregate_logits"]))
                    self.assertTrue(torch.equal(reference["support"], trace["support_scores"]))
                    self.assertEqual(trace["keys"].shape, (7, n + 1, 16))
                    self.assertTrue(torch.equal(model.read(trace["features"]).reshape(7, 2, 8), reference["values"]))
                    self.assertFalse(trace["value_logits"].requires_grad)

    def test_continuation_parity_nonzero_initial_and_state_immutable(self):
        for seed in (10007, 10009, 10037):
            model = old.make_model("cog", seed, 27).eval()
            for n in (8, 16):
                with self.subTest(seed=seed, records=n), torch.inference_mode():
                    k, v, q = random_inputs(n)
                    expected = model(k, v, q)
                    state = model.encode_prefix(k[:, : n // 2], v[:, : n // 2])
                    snapshot = {name: tensor.clone() for name, tensor in state.items()}
                    trace = trace_model(model, k[:, n // 2 :], v[:, n // 2 :], q, state=state)
                    self.assertTrue(torch.equal(expected["values"], trace["value_logits"]))
                    self.assertTrue(torch.equal(expected["aggregate"], trace["aggregate_logits"]))
                    for name in state:
                        self.assertTrue(torch.equal(state[name], snapshot[name]))
                    self.assertGreater(float(trace["initial_memory"].abs().max()), 0)
                    reconstruction = exact_transfer(
                        trace["keys"], trace["payloads"], trace["betas"], trace["reads"], trace["initial_memory"]
                    )["reconstruction"]
                    torch.testing.assert_close(reconstruction, trace["native_message"].double(), atol=1e-6, rtol=0)

    def test_fp64_nonzero_initial_dense_reference_and_residual_sum(self):
        generator = torch.Generator().manual_seed(823167)
        keys = F.normalize(torch.randn(4, 11, 5, generator=generator, dtype=torch.float64), dim=-1)
        values = torch.randn(4, 11, 3, generator=generator, dtype=torch.float64).tanh()
        betas = torch.randn(4, 11, 1, generator=generator, dtype=torch.float64).sigmoid()
        reads = F.normalize(torch.randn(4, 2, 5, generator=generator, dtype=torch.float64), dim=-1)
        initial = torch.randn(4, 5, 3, generator=generator, dtype=torch.float64)
        expected, residuals = dense_reference(keys, values, betas, reads, initial)
        transfer = exact_transfer(keys, values, betas, reads, initial)
        residual = residual_reconstruction(keys, betas, residuals, reads, initial)
        torch.testing.assert_close(transfer["reconstruction"], expected, atol=2e-12, rtol=0)
        torch.testing.assert_close(residual["reconstruction"], expected, atol=2e-12, rtol=0)
        self.assertGreater(float(transfer["initial_contribution"].abs().max()), 0)
        # The source-payload and residual coefficients intentionally differ.
        self.assertGreater(float((transfer["coeff"] - residual["coeff"]).abs().max()), 0.05)
        squeezed = exact_transfer(keys, values, betas.squeeze(-1), reads, initial)
        self.assertTrue(torch.equal(squeezed["coeff"], transfer["coeff"]))

    def test_nonorthogonal_support_is_not_transport(self):
        keys = torch.tensor([[[1.0, 0.0], [0.8, 0.6]]], dtype=torch.float64)
        values = torch.eye(2, dtype=torch.float64)[None]
        betas = torch.ones(1, 2, 1, dtype=torch.float64)
        reads = keys[:, :1]
        transfer = exact_transfer(keys, values, betas, reads)
        torch.testing.assert_close(transfer["coeff"], torch.tensor([[[0.36, 0.8]]], dtype=torch.float64), atol=1e-15, rtol=0)
        # Raw support favors source 0, while actual transport favors source 1.
        support = torch.bmm(reads, keys.transpose(1, 2))
        self.assertEqual(int(support.argmax(-1)), 0)
        self.assertEqual(int(transfer["coeff"].argmax(-1)), 1)
        self.assertGreater(float(transfer["coeff"].sum()), 1.0)
        expected, _ = dense_reference(keys, values, betas, reads, torch.zeros(1, 2, 2, dtype=torch.float64))
        torch.testing.assert_close(transfer["reconstruction"], expected, atol=1e-15, rtol=0)

    def test_orthogonal_writes_and_same_address_overwrite(self):
        values = torch.tensor([[[2.0, 3.0], [5.0, 7.0]]], dtype=torch.float64)
        betas = torch.ones(1, 2, 1, dtype=torch.float64)
        for label, keys, expected_coeff in (
            ("orthogonal", [[[1.0, 0.0], [0.0, 1.0]]], [[[1.0, 0.0], [0.0, 1.0]]]),
            ("overwrite", [[[1.0, 0.0], [1.0, 0.0]]], [[[0.0, 1.0], [0.0, 0.0]]]),
        ):
            with self.subTest(case=label):
                key = torch.tensor(keys, dtype=torch.float64)
                reads = torch.eye(2, dtype=torch.float64)[None]
                actual = exact_transfer(key, values, betas, reads)
                expected = torch.tensor(expected_coeff, dtype=torch.float64)
                self.assertTrue(torch.equal(actual["coeff"], expected))
                self.assertTrue(torch.equal(actual["reconstruction"], torch.bmm(expected, values)))

    def test_actual_fp32_residuals_and_query_insertion_erasure(self):
        model = old.make_model("cog", 10037, 27).eval()
        trace = trace_model(model, *random_inputs(16, seed=671912))
        payload = exact_transfer(trace["keys"], trace["payloads"], trace["betas"], trace["reads"], trace["initial_memory"])
        residual = residual_reconstruction(trace["keys"], trace["betas"], trace["residuals"], trace["reads"], trace["initial_memory"])
        for result in (payload, residual):
            torch.testing.assert_close(result["reconstruction"], trace["native_message"].double(), atol=1e-6, rtol=0)
        torch.testing.assert_close(trace["query_insertion"] + trace["query_erasure"], trace["measured_query_effect"], atol=1e-6, rtol=0)
        torch.testing.assert_close(trace["query_effect_from_residual"], trace["measured_query_effect"], atol=1e-6, rtol=0)
        self.assertGreater(float(trace["query_erasure"].abs().max()), 1e-4)
        # The actual matrix increments provide a second telescoping check.
        telescoped = trace["initial_memory"] + trace["write_deltas"].sum(1)
        torch.testing.assert_close(telescoped, trace["final_memory"], atol=1e-6, rtol=0)
        native_again = decode_messages(model, trace, trace["native_message"])
        self.assertTrue(torch.equal(native_again["value_logits"], trace["value_logits"]))
        original_recurrent = trace["updated_recurrent"].clone()
        no_matrix_write = decode_messages(model, trace, trace["before_query_message"])
        self.assertTrue(torch.equal(original_recurrent, trace["updated_recurrent"]))
        self.assertTrue(torch.isfinite(no_matrix_write["value_logits"]).all())

    def test_invalid_transfer_shapes_types_and_nonfinite(self):
        keys = torch.eye(2, dtype=torch.float64)[None]
        values = keys.clone()
        betas = torch.ones(1, 2, 1, dtype=torch.float64)
        reads = keys[:, :1]
        cases = {
            "keys_rank": (keys[0], values, betas, reads, None),
            "payload_time": (keys, values[:, :1], betas, reads, None),
            "read_width": (keys, values, betas, reads[..., :1], None),
            "beta_time": (keys, values, betas[:, :1], reads, None),
            "initial_shape": (keys, values, betas, reads, torch.zeros(1, 3, 2)),
            "integer": (keys.long(), values, betas, reads, None),
            "nonfinite": (keys, values * torch.nan, betas, reads, None),
        }
        for label, args in cases.items():
            with self.subTest(case=label), self.assertRaises(ValueError):
                exact_transfer(*args)
        with self.assertRaises(ValueError):
            residual_reconstruction(keys, betas[:, :1], values, reads)

    def test_decoder_rejects_changed_shape_dtype_and_wrong_model_family(self):
        model = old.make_model("cog", 10007, 27).eval()
        inputs = random_inputs(8)
        trace = trace_model(model, *inputs)
        with self.assertRaises(ValueError):
            decode_messages(model, trace, trace["native_message"][:, :1])
        with self.assertRaises(ValueError):
            decode_messages(model, trace, trace["native_message"].double())
        with self.assertRaises(ValueError):
            trace_model(old.make_model("delta", 10007, 27).eval(), *inputs)


if __name__ == "__main__":
    unittest.main()
