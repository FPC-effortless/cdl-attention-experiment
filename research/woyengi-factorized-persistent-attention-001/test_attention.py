import unittest
import torch
from attention import FactorizedPersistentAttention


class FACPATests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(1)
        self.model = FactorizedPersistentAttention(
            d_model=32, heads=4, n_entity=4, n_relation=3,
            d_address=8, d_value=16, window=5)

    def test_shapes_and_normalized_routes(self):
        x = torch.randn(2, 7, 32)
        p_addr, p_cont, confidence, p_mix = self.model._routes(x[:, 0])
        for p in (p_addr, p_cont, p_mix):
            torch.testing.assert_close(p.sum(-1), torch.ones(2), atol=1e-6, rtol=1e-6)
            self.assertTrue(torch.all(p >= 0))
        self.assertTrue(torch.all((confidence >= 0) & (confidence <= 1)))
        y, state = self.model(x)
        self.assertEqual(tuple(y.shape), (2, 7, 32))
        self.assertEqual(tuple(state["memory"].shape), (2, 12, 16))
        self.assertLessEqual(state["local_k"].shape[2], 4)

    def test_causal_prefix_invariance(self):
        x = torch.randn(2, 13, 32)
        changed = x.clone()
        changed[:, 8:] = torch.randn_like(changed[:, 8:]) * 7
        with torch.no_grad():
            y, _ = self.model(x)
            z, _ = self.model(changed)
        torch.testing.assert_close(y[:, :8], z[:, :8], atol=1e-6, rtol=1e-6)

    def test_streaming_matches_one_shot(self):
        x = torch.randn(2, 19, 32)
        with torch.no_grad():
            full, full_state = self.model(x)
            a, state = self.model(x[:, :6])
            b, state = self.model(x[:, 6:11], state)
            c, state = self.model(x[:, 11:], state)
        torch.testing.assert_close(full, torch.cat((a, b, c), 1), atol=1e-6, rtol=1e-6)
        for name in ("memory", "local_k", "local_v"):
            torch.testing.assert_close(full_state[name], state[name], atol=1e-6, rtol=1e-6)

    def test_finite_gradients(self):
        x = torch.randn(2, 9, 32, requires_grad=True)
        y, _ = self.model(x)
        y.square().mean().backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all())
        for name, parameter in self.model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)

    def test_double_precision_input_gradcheck(self):
        model = FactorizedPersistentAttention(
            d_model=8, heads=2, n_entity=2, n_relation=2,
            d_address=4, d_value=4, window=2).double()
        x = torch.randn(1, 2, 8, dtype=torch.double, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(
            lambda z: model(z)[0], (x,), eps=1e-6, atol=2e-4, rtol=2e-3))

    def test_convex_commit_bound_and_zero_write(self):
        old = torch.randn(2, 12, 16)
        target = torch.randn(2, 16)
        p_addr = torch.softmax(torch.randn(2, 12), dim=-1)
        eta = torch.sigmoid(torch.randn(2, 1))
        updated = self.model._commit(old, p_addr, eta, target)
        self.assertTrue(torch.isfinite(updated).all())
        bound = torch.maximum(old.norm(dim=-1), target.norm(dim=-1).unsqueeze(1))
        self.assertTrue(torch.all(updated.norm(dim=-1) <= bound + 1e-6))
        unchanged = self.model._commit(old, p_addr, torch.zeros_like(eta), target)
        torch.testing.assert_close(unchanged, old, atol=0, rtol=0)

    def test_window_one_and_relative_bias(self):
        model = FactorizedPersistentAttention(d_model=16, heads=4, n_entity=2,
                                              n_relation=2, d_address=4,
                                              d_value=8, window=1)
        x = torch.randn(2, 6, 16)
        y, state = model(x)
        self.assertEqual(tuple(y.shape), (2, 6, 16))
        self.assertEqual(state["local_k"].shape[2], 0)
        y.square().mean().backward()
        self.assertIsNotNone(model.relative_bias.grad)
        self.assertTrue(torch.isfinite(model.relative_bias.grad).all())

    def test_state_round_trip(self):
        x = torch.randn(2, 14, 32)
        with torch.no_grad():
            _, state = self.model(x[:, :9])
            expected, _ = self.model(x[:, 9:], state)
            copied = {k: v.clone() for k, v in state.items()}
            actual, _ = self.model(x[:, 9:], copied)
        torch.testing.assert_close(expected, actual, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
