"""CPU unit evidence for the independent oracle, not CUDA/model qualification."""

from pathlib import Path
import sys
import unittest

import torch

from scan_oracle import analytic_scalar_vjp, serial_scalar_scan

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cog-structure-002"))
import runtime as rt


class SerialOracleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        self.generator = torch.Generator(device="cpu").manual_seed(9301)

    def randn(self, *shape):
        return torch.randn(*shape, generator=self.generator, dtype=torch.float64)

    def assert_close(self, actual, expected):
        torch.testing.assert_close(actual, expected, atol=1e-11, rtol=1e-11)

    def compare_vjps(self, z, a, s, dy, dlast):
        operands = tuple(x.detach().requires_grad_() for x in (z, a) + (() if s is None else (s,)))
        z, a = operands[:2]
        s = None if s is None else operands[2]
        serial_y, serial_last = serial_scalar_scan(z, a, s)
        serial_grads = torch.autograd.grad((serial_y, serial_last), operands,
                                          (dy, dlast))
        analytical = analytic_scalar_vjp(z, a, s, dy, dlast)
        if s is None:
            self.assertIsNone(analytical[2])
            analytical = analytical[:2]
        for result, expected in zip(analytical, serial_grads):
            self.assert_close(result, expected)
        for reverse in (True, False):
            with self.subTest(reverse=reverse):
                y, last = rt.scalar_scan(z, a, s, reverse=reverse)
                grads = torch.autograd.grad((y, last), operands, (dy, dlast))
                self.assert_close(y, serial_y)
                self.assert_close(last, serial_last)
                for result, expected in zip(grads, analytical):
                    self.assert_close(result, expected)

    def test_hand_calculated_forward_and_two_output_vjp(self):
        z = torch.tensor([[[1.], [4.], [-2.]]], dtype=torch.float64)
        a = torch.tensor([[[.5], [.25], [1.]]], dtype=torch.float64)
        s = torch.tensor([[2.]], dtype=torch.float64)
        dy = torch.tensor([[[1.], [2.], [3.]]], dtype=torch.float64)
        dlast = torch.tensor([[7.]], dtype=torch.float64)
        y, last = serial_scalar_scan(z, a, s)
        torch.testing.assert_close(y, torch.tensor([[[1.5], [3.375], [3.375]]],
                                                  dtype=torch.float64), atol=0, rtol=0)
        torch.testing.assert_close(last, y[:, -1], atol=0, rtol=0)
        dz, da, ds = analytic_scalar_vjp(z, a, s, dy, dlast)
        for actual, expected in ((dz, [[[2.], [9.], [0.]]]),
                                 (da, [[[4.], [-30.], [53.75]]]), (ds, [[2.]])):
            torch.testing.assert_close(actual, torch.tensor(expected, dtype=torch.float64),
                                       atol=0, rtol=0)

    def test_hierarchy_and_serial_gradients_across_chunk_boundaries(self):
        for length in (1, 3, 63, 64, 65, 127, 129, 2048):
            for carried in (False, True):
                with self.subTest(length=length, carried=carried):
                    z = self.randn(2, length, 4)
                    a = .5 + .49 * torch.rand(z.shape, generator=self.generator, dtype=z.dtype)
                    s = self.randn(2, 4) if carried else None
                    self.compare_vjps(z, a, s, self.randn(*z.shape), self.randn(2, 4))

    def test_exact_zero_and_one_gates(self):
        for case in ("zero", "one", "mixed"):
            with self.subTest(gates=case):
                z = self.randn(2, 65, 4)
                a = torch.zeros_like(z) if case == "zero" else torch.ones_like(z)
                if case == "mixed":
                    a[:, ::3] = 0
                    a[:, 1::3] = .5
                s = self.randn(2, 4)
                self.compare_vjps(z, a, s, self.randn(*z.shape), self.randn(2, 4))
                y, _ = serial_scalar_scan(z, a, s)
                if case == "zero":
                    torch.testing.assert_close(y, z, atol=0, rtol=0)
                elif case == "one":
                    torch.testing.assert_close(y, s[:, None].expand_as(z), atol=0, rtol=0)

    def test_noncontiguous_operands_and_cotangents(self):
        length = 65
        z = self.randn(2, 8, length * 2).permute(0, 2, 1)[:, ::2, ::2]
        a = (.5 + .49 * self.randn(2, 8, length * 2).sigmoid()).permute(0, 2, 1)[:, ::2, ::2]
        dy = self.randn(2, 8, length * 2).permute(0, 2, 1)[:, ::2, ::2]
        s, dlast = self.randn(2, 8)[:, ::2], self.randn(2, 8)[:, ::2]
        for value in (z, a, s, dy, dlast):
            self.assertFalse(value.is_contiguous())
        original = [value.clone() for value in (z, a, s, dy, dlast)]
        self.compare_vjps(z, a, s, dy, dlast)
        for value, before in zip((z, a, s, dy, dlast), original):
            torch.testing.assert_close(value, before, atol=0, rtol=0)

    def test_terminal_only_cotangent_and_optional_terminal(self):
        z = self.randn(1, 129, 4)
        a = torch.full_like(z, .99)
        s = self.randn(1, 4)
        self.compare_vjps(z, a, s, torch.zeros_like(z), self.randn(1, 4))
        dy = self.randn(*z.shape)
        without = analytic_scalar_vjp(z, a, s, dy)
        explicit = analytic_scalar_vjp(z, a, s, dy, torch.zeros_like(s))
        for left, right in zip(without, explicit):
            torch.testing.assert_close(left, right, atol=0, rtol=0)

    def test_serial_gradcheck_and_compact_terminal(self):
        z = self.randn(1, 3, 2).requires_grad_()
        a = torch.full_like(z, .8, requires_grad=True)
        s = self.randn(1, 2).requires_grad_()
        self.assertTrue(torch.autograd.gradcheck(serial_scalar_scan, (z, a, s)))
        _, last = serial_scalar_scan(z, a, s)
        self.assertEqual(last.untyped_storage().nbytes(), last.numel() * last.element_size())

    def test_input_contract_rejects_invalid_shapes(self):
        z, a = self.randn(1, 3, 2), self.randn(1, 3, 2)
        for bad_z, bad_a, bad_s in ((z[:, :0], a[:, :0], None),
                                    (z, a[:, :2], None),
                                    (z, a, self.randn(1, 3))):
            with self.subTest(shape=bad_z.shape):
                with self.assertRaises(ValueError):
                    serial_scalar_scan(bad_z, bad_a, bad_s)
        with self.assertRaises(ValueError):
            analytic_scalar_vjp(z, a, None, self.randn(1, 2, 2))
        with self.assertRaises(ValueError):
            analytic_scalar_vjp(z, a, None, torch.zeros_like(z), self.randn(1, 3))


if __name__ == "__main__":
    unittest.main(verbosity=2)
