"""Independent numerical checks for the forward-only protected solve."""
from __future__ import annotations

import unittest

import torch

from protected_ridge import fit_delta, protection_complement, retention_subspace


class ProtectedRidgeTests(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator().manual_seed(230612)
        self.X = torch.randn(71, 9, generator=self.rng, dtype=torch.float64)
        self.R = torch.randn(71, 4, generator=self.rng, dtype=torch.float64)
        self.Q = torch.randn(9, 3, generator=self.rng, dtype=torch.float64)

    def test_unprotected_matches_augmented_least_squares(self):
        ridge = 0.4
        delta, receipt = fit_delta(self.X, self.R, ridge=ridge)
        # Independent reference via rectangular least squares, not normal equations.
        augmented_X = torch.cat((self.X, ridge**0.5 * torch.eye(9, dtype=torch.float64)))
        augmented_R = torch.cat((self.R, torch.zeros(9, 4, dtype=torch.float64)))
        expected = torch.linalg.lstsq(augmented_X, augmented_R).solution.T
        torch.testing.assert_close(delta, expected, atol=2e-14, rtol=2e-13)
        self.assertEqual(receipt["protected_rank"], 0)

    def test_protected_matches_independent_kkt_solution(self):
        ridge = 0.7
        delta, receipt = fit_delta(self.X, self.R, self.Q, ridge=ridge)
        # KKT solve works in original coordinates with Lagrange multipliers.
        H = self.X.T @ self.X + ridge * torch.eye(9, dtype=torch.float64)
        kkt = torch.cat((torch.cat((H, self.Q), 1), torch.cat((self.Q.T, torch.zeros(3, 3, dtype=torch.float64)), 1)), 0)
        rhs = torch.cat((self.X.T @ self.R, torch.zeros(3, 4, dtype=torch.float64)), 0)
        expected = torch.linalg.solve(kkt, rhs)[:9].T
        torch.testing.assert_close(delta, expected, atol=3e-14, rtol=3e-13)
        torch.testing.assert_close(delta @ self.Q, torch.zeros(4, 3, dtype=torch.float64), atol=2e-14, rtol=0)
        self.assertLess(receipt["normal_equation_residual_relative_norm"], 1e-13)

    def test_stationary_and_minimum_under_feasible_perturbations(self):
        ridge = 0.3
        delta, receipt = fit_delta(self.X, self.R, self.Q, ridge=ridge)
        _, N, _ = protection_complement(self.Q, 9)
        gradient = (self.X.T @ (self.X @ delta.T - self.R) + ridge * delta.T)
        torch.testing.assert_close(N.T @ gradient, torch.zeros(6, 4, dtype=torch.float64), atol=3e-14, rtol=0)
        baseline = (self.X @ delta.T - self.R).square().sum() + ridge * delta.square().sum()
        for scale in (1e-4, 0.1, 1.0):
            feasible = delta + scale * torch.randn(4, 6, generator=self.rng, dtype=torch.float64) @ N.T
            objective = (self.X @ feasible.T - self.R).square().sum() + ridge * feasible.square().sum()
            self.assertGreater(float(objective), float(baseline))
        self.assertLess(receipt["penalized_objective"], receipt["baseline_residual_sum_squares"])

    def test_redundant_and_zero_protection(self):
        base, _ = fit_delta(self.X, self.R, self.Q)
        redundant = torch.cat((self.Q, self.Q[:, :1], 3 * self.Q[:, 1:2], torch.zeros(9, 2, dtype=torch.float64)), 1)
        other, receipt = fit_delta(self.X, self.R, redundant)
        torch.testing.assert_close(base, other, atol=2e-14, rtol=2e-13)
        self.assertEqual(receipt["protected_rank"], 3)
        unconstrained, _ = fit_delta(self.X, self.R)
        zero, receipt = fit_delta(self.X, self.R, torch.zeros(9, 4, dtype=torch.float64))
        torch.testing.assert_close(unconstrained, zero, atol=1e-14, rtol=1e-13)
        self.assertEqual(receipt["protected_rank"], 0)

    def test_full_rank_requires_zero_update(self):
        for Q in (torch.eye(9, dtype=torch.float64), torch.randn(9, 14, generator=self.rng, dtype=torch.float64)):
            delta, receipt = fit_delta(self.X, self.R, Q)
            self.assertEqual(torch.count_nonzero(delta), 0)
            self.assertEqual(receipt["free_dimension"], 0)
            self.assertIsNone(receipt["normal_matrix_condition"])

    def test_forward_only_no_mutation_or_implicit_bias(self):
        X, R, Q = self.X.float().requires_grad_(), self.R.float().requires_grad_(), self.Q.float().requires_grad_()
        snapshots = [x.detach().clone() for x in (X, R, Q)]
        delta, receipt = fit_delta(X, R, Q)
        self.assertFalse(delta.requires_grad)
        self.assertEqual(delta.dtype, torch.float64)
        self.assertEqual(delta.shape, (4, 9))
        self.assertFalse(receipt["implicit_bias_update"])
        for original, snapshot in zip((X, R, Q), snapshots):
            self.assertIsNone(original.grad)
            self.assertTrue(torch.equal(original, snapshot))

    def test_rank_threshold_is_explicit(self):
        Q = torch.diag(torch.tensor([1., 1e-7, 1e-12, 0., 0., 0., 0., 0., 0.], dtype=torch.float64))
        _, receipt = fit_delta(self.X, self.R, Q, rtol=1e-10)
        self.assertEqual(receipt["protected_rank"], 2)
        self.assertEqual(receipt["rank_threshold"], 1e-10)

    def test_rank_deficient_inputs_remain_well_defined_with_ridge(self):
        X = self.X.clone()
        X[:, 4:] = X[:, :1]
        delta, receipt = fit_delta(X, self.R, self.Q, ridge=0.8)
        self.assertTrue(torch.isfinite(delta).all())
        self.assertLess(receipt["normal_equation_residual_relative_norm"], 1e-12)
        torch.testing.assert_close(delta @ self.Q, torch.zeros(4, 3, dtype=torch.float64), atol=2e-14, rtol=0)

    def test_explicit_constant_feature_can_protect_bias(self):
        augmented_X = torch.cat((self.X, torch.ones(71, 1, dtype=torch.float64)), 1)
        constant_direction = torch.zeros(10, 1, dtype=torch.float64)
        constant_direction[-1] = 1
        delta, receipt = fit_delta(augmented_X, self.R, constant_direction)
        self.assertEqual(receipt["input_dimension"], 10)
        self.assertEqual(float(delta[:, -1].abs().max()), 0.0)

    def test_retention_subspace_preserves_only_declared_directions(self):
        Q, receipt = retention_subspace(self.X, rank=3)
        delta, _ = fit_delta(self.X, self.R, Q)
        torch.testing.assert_close(Q.T @ Q, torch.eye(3, dtype=torch.float64), atol=1e-14, rtol=0)
        torch.testing.assert_close(delta @ Q, torch.zeros(4, 3, dtype=torch.float64), atol=1e-14, rtol=0)
        self.assertFalse(receipt["all_examples_protected"])
        self.assertGreater(float((self.X @ delta.T).abs().max()), 1e-4)

    def test_rejects_invalid_inputs(self):
        for ridge in (0, -1, float("nan"), float("inf")):
            with self.subTest(ridge=ridge), self.assertRaises(ValueError):
                fit_delta(self.X, self.R, ridge=ridge)
        for rtol in (0, -1, float("nan")):
            with self.subTest(rtol=rtol), self.assertRaises(ValueError):
                fit_delta(self.X, self.R, self.Q, rtol=rtol)
        invalid = self.X.clone()
        invalid[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            fit_delta(invalid, self.R)
        with self.assertRaises(ValueError):
            fit_delta(self.X, self.R[:-1])
        with self.assertRaises(ValueError):
            fit_delta(self.X, self.R, self.Q[:-1])


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
