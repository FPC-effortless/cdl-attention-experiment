"""Engineering checks; these tests do not train or qualify a research model."""

import hashlib
import importlib
import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from models import make_model, parameter_count


HERE = Path(__file__).resolve().parent
FAMILIES = ("cog", "delta", "gru", "attention")


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def fixture(self, batch=3, records=8):
        g = torch.Generator().manual_seed(4121)
        k = torch.rand(batch, 16, generator=g).argsort(-1)[:, :records]
        v = torch.randint(8, (batch, records), generator=g)
        tokens = torch.randint(1, 48, (batch, 11), generator=g)
        tokens[0, -3:] = 0
        return k, v, tokens

    def test_parameter_matching_and_seed_initialization(self):
        models = [make_model(f, 3307, 48) for f in FAMILIES]
        for family, model in zip(FAMILIES, models):
            with self.subTest(family=family):
                self.assertLessEqual(abs(parameter_count(model) - 24000), 240)
                repeated = make_model(family, 3307, 48)
                self.assertEqual(model.state_dict().keys(), repeated.state_dict().keys())
                for key, value in model.state_dict().items():
                    self.assertTrue(torch.equal(value, repeated.state_dict()[key]), key)
                for name in ("query_encoder", "key", "val", "typ", "norm", "read", "agg"):
                    expected = getattr(models[0], name).state_dict()
                    actual = getattr(model, name).state_dict()
                    for key in expected:
                        self.assertTrue(torch.equal(expected[key], actual[key]), (family, name, key))

    def test_cached_streamed_and_serialized_answers(self):
        import io
        k, v, tokens = self.fixture()
        for family in FAMILIES:
            with self.subTest(family=family), torch.no_grad():
                model = make_model(family, 3307, 48).eval()
                whole = model(k, v, tokens)
                state = model.encode_prefix(k, v)
                saved = {key: value.clone() for key, value in state.items()}
                cached = model.answer(state, tokens)
                streamed = model.encode_prefix(k[:, :3], v[:, :3])
                streamed = model.encode_prefix(k[:, 3:], v[:, 3:], streamed)
                resumed = model.answer(streamed, tokens)
                buffer = io.BytesIO()
                torch.save(state, buffer)
                buffer.seek(0)
                restored = model.answer(torch.load(buffer, weights_only=True), tokens)
                for key in ("values", "aggregate"):
                    torch.testing.assert_close(whole[key], cached[key], rtol=2e-5, atol=2e-6)
                    torch.testing.assert_close(whole[key], resumed[key], rtol=2e-5, atol=2e-6)
                    torch.testing.assert_close(cached[key], restored[key], rtol=0, atol=0)
                for key in state:
                    self.assertTrue(torch.equal(state[key], saved[key]), "answer mutated prefix state")
                self.assertEqual(tuple(whole["support"].shape), (3, 2, 8))

    def test_finite_gradients_including_auxiliary_heads(self):
        k, v, tokens = self.fixture()
        for family in FAMILIES:
            with self.subTest(family=family):
                model = make_model(family, 3917, 48)
                result = model(k, v, tokens)
                loss = F.cross_entropy(result["values"].flatten(0, 1), v[:, :2].flatten())
                loss += F.cross_entropy(result["aggregate"], v[:, :2].sum(-1) % 8)
                indices = torch.tensor([0, 1]).expand(k.shape[0], -1)
                loss += F.cross_entropy(result["support"].flatten(0, 1), indices.flatten())
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                for name, parameter in model.named_parameters():
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertTrue(torch.isfinite(parameter.grad).all(), name)

    def test_bounded_state_and_backing_storage(self):
        k, v, _ = self.fixture(records=16)
        expected_per_batch = {"cog": 640, "delta": 512, "gru": 128, "attention": 640}
        for family in FAMILIES:
            with self.subTest(family=family), torch.no_grad():
                model = make_model(family, 3917, 48)
                eight = model.encode_prefix(k[:, :8], v[:, :8])
                sixteen = model.encode_prefix(k, v)
                b8, b16 = model.state_bytes(eight), model.state_bytes(sixteen)
                self.assertEqual(b8["logical_bytes"], 3 * expected_per_batch[family])
                self.assertEqual(b8["backing_bytes"], b8["logical_bytes"])
                self.assertEqual(b16["backing_bytes"], b16["logical_bytes"])
                self.assertEqual(b16["logical_bytes"], b8["logical_bytes"] * (2 if family == "attention" else 1))

    def test_padding_does_not_change_query(self):
        k, v, tokens = self.fixture()
        for family in FAMILIES:
            with self.subTest(family=family), torch.no_grad():
                model = make_model(family, 4013, 48).eval()
                short = model(k, v, tokens)
                padded = model(k, v, F.pad(tokens, (0, 9)))
                for name in short:
                    torch.testing.assert_close(short[name], padded[name], rtol=2e-5, atol=3e-6)

    def test_historical_direct_delta_port(self):
        pins = {
            "recovered019.py": "7c6042b63c3642c9116cee93c1c152c731cfde79b8c208adf8d6d251960ab376",
            "run020.py": "21c80f621f9cac62e9f9c4152ac8e278398785ebd7b2ed406ab425a3590c0004",
            "repair020.py": "9afc015a8f37bc21d94531c7a7bc9b9a0fcebcc236b31de36cadc76899aa5107",
        }
        for name, digest in pins.items():
            self.assertEqual(hashlib.sha256((HERE / "vendor" / name).read_bytes()).hexdigest(), digest)
        sys.path.insert(0, str(HERE / "vendor"))
        try:
            historical = importlib.import_module("repair020")
        finally:
            sys.path.pop(0)
        new = make_model("cog", 7129, 48).eval()
        old = historical.Model("direct_delta", new.ff).eval()
        # Preserve the historical module rather than rewriting its implementation.
        new.block.load_state_dict(old.block.state_dict(), strict=True)
        new.key.load_state_dict(old.key.state_dict())
        new.val.load_state_dict(old.val.state_dict())
        with torch.no_grad():
            new.typ.weight.copy_(old.typ.weight[:2])
        for name in ("norm", "read", "agg"):
            getattr(new, name).load_state_dict(getattr(old, name).state_dict())
        k, v, _ = self.fixture()
        torch.manual_seed(1619)
        query = torch.randn(k.shape[0], 32)
        with torch.no_grad():
            records = old.key(k) + old.val(v) + old.typ.weight[0]
            h = torch.cat((records, query[:, None]), 1)
            mask = torch.arange(h.shape[1])[None, :] < k.shape[1]
            hidden = old.norm(old.block.forward_pair(h, mask.expand(k.shape[0], -1), query[:, None].expand(-1, 2, -1)))
            expected = {"values": old.read(hidden).reshape(-1, 2, 8), "aggregate": old.agg(hidden)}
            prefix = new.encode_prefix(k, v)
            actual = new.answer_encoded(prefix, query)
            for name in expected:
                torch.testing.assert_close(actual[name], expected[name], rtol=2e-5, atol=3e-6)
            updated, _, _ = new.block.step(query, prefix)
            self.assertFalse(torch.equal(updated["matrix"], prefix["matrix"]))
            self.assertFalse(torch.equal(updated["recurrent"], prefix["recurrent"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
