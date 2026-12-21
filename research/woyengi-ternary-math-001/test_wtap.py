import unittest

import torch
from torch import nn

from run_pilot import PEAK_LR, WTAPDenseLinear, learning_rate


class TestWTAPDense(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)

    def test_has_ternary_weights_and_no_master_matrix(self):
        source = nn.Linear(7, 5, bias=True)
        layer = WTAPDenseLinear(source, "hold")
        values = set(layer.trits.unique().tolist())
        self.assertLessEqual(values, {-1, 0, 1})
        self.assertFalse(hasattr(layer, "weight"))
        self.assertEqual(tuple(layer.evidence.shape), (5, 7))
        self.assertEqual(tuple(layer.row_v.shape), (5,))
        self.assertEqual(tuple(layer.col_v.shape), (7,))

    def test_autograd_captures_weight_gradient_and_input_gradient(self):
        source = nn.Linear(7, 5, bias=True)
        layer = WTAPDenseLinear(source, "hold")
        x = torch.randn(3, 11, 7, requires_grad=True)
        y = layer(x)
        loss = y.square().mean()
        loss.backward()
        self.assertIsNotNone(layer.pending_grad)
        self.assertEqual(tuple(layer.pending_grad.shape), (5, 7))
        self.assertTrue(torch.isfinite(layer.pending_grad).all())
        self.assertIsNotNone(x.grad)
        self.assertIsNotNone(layer.row_scale.grad)
        self.assertIsNotNone(layer.bias.grad)

    def test_subthreshold_evidence_accumulates_until_a_trit_flip(self):
        source = nn.Linear(4, 2, bias=False)
        with torch.no_grad():
            source.weight.zero_()
        layer = WTAPDenseLinear(source, "hold")
        for _ in range(20):
            layer.pending_grad = torch.ones_like(layer.evidence) / layer.row_scale.detach()[:, None]
            layer.apply_wtap_update(1.0)
        self.assertTrue(bool((layer.trits == -1).any()))
        self.assertTrue(torch.isfinite(layer.evidence).all())

    def test_saturation_policy_is_explicit(self):
        source = nn.Linear(4, 2, bias=False)
        with torch.no_grad():
            source.weight.fill_(1.0)
        hold = WTAPDenseLinear(source, "hold")
        project = WTAPDenseLinear(source, "project")
        with torch.no_grad():
            hold.trits.fill_(1)
            project.trits.fill_(1)
        for _ in range(20):
            # Negative dL/d(trit) creates positive outward evidence at an already-positive trit.
            hold.pending_grad = -torch.ones_like(hold.evidence) / hold.row_scale.detach()[:, None]
            project.pending_grad = -torch.ones_like(project.evidence) / project.row_scale.detach()[:, None]
            hold.apply_wtap_update(1.0)
            project.apply_wtap_update(1.0)
        self.assertTrue(bool((hold.evidence > 0).any()))
        self.assertTrue(torch.allclose(project.evidence, torch.zeros_like(project.evidence)))
        self.assertTrue(bool((hold.trits == 1).all()))
        self.assertTrue(bool((project.trits == 1).all()))

    def test_lr_schedule_is_finite_and_decays(self):
        values = [learning_rate(i) for i in range(256)]
        self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in values))
        self.assertGreater(values[0], 0.0)
        self.assertGreater(values[128], values[-1])
        self.assertAlmostEqual(values[-1], 0.1 * PEAK_LR, places=10)


if __name__ == "__main__":
    unittest.main()
