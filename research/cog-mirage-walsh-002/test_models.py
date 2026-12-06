"""Reproducible engineering gates for the combined models, not quality tests."""

import io
import json
from pathlib import Path
import time
import unittest

import torch

import models
from models import ARMS, NativeLM, SlowPath, build_model, parameter_breakdown

MODEL_RESULTS = []
RESTORE_RESULTS = []
SLOW_EQUIVALENCE = {}


class ModelIntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_all_arms_causality_chunking_and_backward(self):
        generator = torch.Generator().manual_seed(620)
        tokens = torch.randint(256, (2, 69), generator=generator)
        for arm in ARMS:
            with self.subTest(arm=arm):
                model = build_model(arm).eval()
                with torch.no_grad():
                    full, _ = model(tokens, carry=True)
                    pieces, state, offset = [], None, 0
                    for length in (7, 25, 1, 19, 17):
                        output, state = model(tokens[:, offset:offset + length], state, carry=True)
                        pieces.append(output)
                        offset += length
                    chunked = torch.cat(pieces, 1)
                    pieces, state = [], None
                    for offset in range(tokens.shape[1]):
                        output, state = model(tokens[:, offset:offset + 1], state, carry=True)
                        pieces.append(output)
                    streamed = torch.cat(pieces, 1)
                    changed = tokens.clone()
                    changed[:, 41:] = (changed[:, 41:] + 93) % 256
                    altered = model(changed)
                    torch.testing.assert_close(full, chunked, atol=3e-6, rtol=2e-5)
                    torch.testing.assert_close(full, streamed, atol=3e-6, rtol=2e-5)
                    torch.testing.assert_close(full[:, :41], altered[:, :41], atol=3e-6, rtol=2e-5)
                model.train()
                model.zero_grad(set_to_none=True)
                output = model(tokens)
                self.assertEqual(tuple(output.shape), (2, 69, 256))
                output.square().mean().backward()
                gradients = [p.grad for p in model.parameters() if p.grad is not None]
                self.assertTrue(gradients)
                self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients))
                MODEL_RESULTS.append({
                    "arm": arm, **parameter_breakdown(model),
                    "chunk_max_abs": float((full - chunked).abs().max()),
                    "token_max_abs": float((full - streamed).abs().max()),
                    "causal_prefix": True, "finite_backward": True,
                })

    def test_initialization_pairing_and_exact_inherited_baselines(self):
        baseline = build_model("native").state_dict()
        for arm in ARMS:
            if arm == "transformer":
                continue
            model = build_model(arm)
            core = model.native if hasattr(model, "native") else model
            actual = core.state_dict()
            for key, value in baseline.items():
                if ".ff." not in key:
                    self.assertTrue(torch.equal(value, actual[key]), (arm, key))
        for left_arm, right_arm in (("walsh", "band"), ("combined_cross", "combined_geo"), ("native_cross", "native_geo")):
            left = build_model(left_arm).state_dict()
            right = build_model(right_arm).state_dict()
            self.assertEqual(left.keys(), right.keys())
            self.assertTrue(all(torch.equal(left[key], right[key]) for key in left))
        for arm, kind in (("native", "HH"), ("transformer", "A0")):
            torch.manual_seed(17)
            reference = NativeLM(kind).state_dict()
            actual = build_model(arm).state_dict()
            self.assertEqual(reference.keys(), actual.keys())
            self.assertTrue(all(torch.equal(reference[key], actual[key]) for key in reference))

    def test_active_slow_restore_and_bus_reset(self):
        generator = torch.Generator().manual_seed(728)
        tokens = torch.randint(256, (2, 97), generator=generator)
        for arm in ("native_slow", "walsh_slow", "band_slow", "combined_cross", "combined_geo"):
            with self.subTest(arm=arm), torch.no_grad():
                model = build_model(arm).eval()
                for side in model.slow:
                    side.proj.weight.copy_(torch.randn(side.proj.weight.shape, generator=generator) * .03)
                if model.bus is not None:
                    model.bus.block = 7
                    model.bus.reset = 2
                full = model(tokens)
                first, state = model(tokens[:, :38], carry=True)
                buffer = io.BytesIO()
                torch.save(state, buffer)
                buffer.seek(0)
                # Only this locally created state is deserialized; it contains BusState.
                restored = torch.load(buffer, weights_only=False)
                second = model(tokens[:, 38:], restored)
                joined = torch.cat((first, second), 1)
                torch.testing.assert_close(full, joined, atol=3e-6, rtol=2e-5)
                for side in model.slow:
                    side.proj.weight.zero_()
                without_slow = model(tokens)
                difference = float((full - without_slow).abs().max())
                self.assertGreater(difference, 1e-6)
                RESTORE_RESULTS.append({
                    "arm": arm, "restore_max_abs": float((full - joined).abs().max()),
                    "slow_output_difference": difference,
                    "bus_block": None if model.bus is None else model.bus.block,
                    "bus_reset": None if model.bus is None else model.bus.reset,
                })

    def test_original_fused_wrapper_equivalence(self):
        tokens = torch.randint(256, (2, 97), generator=torch.Generator().manual_seed(812))
        for arm in ("native_cross", "native_geo"):
            model = build_model(arm).eval()
            original = models._fusion.FusedHH(model.native, model.bus).eval()
            with torch.no_grad():
                torch.testing.assert_close(model(tokens), original(tokens), atol=0, rtol=0)

    def test_slow_subgraph_forward_and_gradient_equivalence(self):
        torch.manual_seed(91)
        extracted = SlowPath().double()
        original = models._native.Side().double()
        with torch.no_grad():
            extracted.proj.weight.normal_(0, .03)
            original.norm.load_state_dict(extracted.norm.state_dict())
            original.inp.load_state_dict(extracted.inp.state_dict())
            original.retention.copy_(extracted.retention)
            original.proj.weight.zero_()
            original.proj.weight[:, :8].copy_(extracted.proj.weight)
        x = torch.randn(2, 35, 128, dtype=torch.float64, requires_grad=True)
        y = x.detach().clone().requires_grad_(True)
        a, state_a = extracted(x)
        b, state_b = original(y)
        torch.testing.assert_close(a, b, atol=1e-14, rtol=1e-12)
        torch.testing.assert_close(state_a, state_b[0], atol=1e-14, rtol=1e-12)
        a.square().sum().backward()
        b.square().sum().backward()
        torch.testing.assert_close(x.grad, y.grad, atol=1e-14, rtol=1e-12)
        SLOW_EQUIVALENCE.update({
            "forward_max_abs": float((a - b).abs().max().detach()),
            "input_grad_max_abs": float((x.grad - y.grad).abs().max()),
        })


if __name__ == "__main__":
    started = time.perf_counter()
    suite = unittest.defaultTestLoader.loadTestsFromModule(__import__(__name__))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    evidence = {
        "evidence_kind": "engineering_fixture", "scientific_training_results": False,
        "torch_version": str(torch.__version__), "tests_run": result.testsRun,
        "failures": len(result.failures), "errors": len(result.errors),
        "passed": result.wasSuccessful(), "elapsed_seconds": time.perf_counter() - started,
        "models": MODEL_RESULTS, "active_slow_restore": RESTORE_RESULTS,
        "slow_subgraph_equivalence": SLOW_EQUIVALENCE,
    }
    destination = Path(__file__).resolve().parent / "evidence" / "model_integrity.json"
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(evidence, indent=2) + "\n")
    raise SystemExit(0 if result.wasSuccessful() else 1)
