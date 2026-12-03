"""Full-controller parity only: no optimizer updates or new task evaluation."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'cog_agent_memory_006'))
from models import build_model, state_map
from observations import FEATURE_DIM, HEAD_SIZES
from cog_pair_free_009.decode_adapter import bind_single_event_decode

CHECKPOINT = ROOT/'cog_agent_memory_006/remote_output/cog-agent-memory-006/fits/cog/complete.pt'
CHECKPOINT_SHA256 = '28225f51c38006c03db555a4645c0879106b89a1f5626fef92da94e4a5f0c273'
MEASUREMENTS = []


def flat_state(state):
    result = []
    state_map(state, lambda value: result.append(value))
    return result


class FullControllerDecodeChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        assert hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest() == CHECKPOINT_SHA256
        checkpoint = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
        cls.model = build_model('cog', FEATURE_DIM, HEAD_SIZES, 60601, 256)
        cls.model.load_state_dict(checkpoint['model'], strict=True)

    def pair(self, dtype=torch.float32):
        reference = copy.deepcopy(self.model).to(dtype=dtype).eval()
        candidate = copy.deepcopy(reference)
        counts = bind_single_event_decode(candidate)
        for name, weight in reference.state_dict().items():
            self.assertTrue(torch.equal(weight, candidate.state_dict()[name]))
        return reference, candidate, counts

    def test_untouched_prefill_is_bitwise_equal(self):
        reference, candidate, counts = self.pair()
        x = torch.randn(3, 65, FEATURE_DIM, generator=torch.Generator().manual_seed(90001))
        with torch.inference_mode():
            y, state = reference(x)
            actual, carried = candidate(x)
        for name in y:
            self.assertTrue(torch.equal(y[name], actual[name]))
        for a, b in zip(flat_state(state), flat_state(carried)):
            self.assertTrue(torch.equal(a, b))
        self.assertEqual(counts, [{'single_event_calls': 0, 'original_prefill_calls': 1}]*2)

    def test_carried_decode_and_mixed_chunks_keep_state_and_choices(self):
        for dtype, tolerance in ((torch.float64, 1e-10), (torch.float32, 2e-4)):
            reference, candidate, counts = self.pair(dtype)
            x = torch.randn(3, 193, FEATURE_DIM, dtype=dtype,
                            generator=torch.Generator().manual_seed(90002))
            state = carried = None
            cursor = 0
            max_logit = max_state = 0.
            chunks = [33] + [1]*128 + [32]
            with torch.inference_mode():
                for length in chunks:
                    features = x[:, cursor:cursor+length]
                    cursor += length
                    y, state = reference(features, state)
                    actual, carried = candidate(features, carried)
                    for name in y:
                        torch.testing.assert_close(actual[name], y[name], atol=tolerance, rtol=tolerance)
                        self.assertTrue(torch.equal(actual[name].argmax(-1), y[name].argmax(-1)))
                        max_logit = max(max_logit, float((actual[name]-y[name]).abs().max()))
                    for a, b in zip(flat_state(state), flat_state(carried)):
                        torch.testing.assert_close(a, b, atol=tolerance, rtol=tolerance)
                        max_state = max(max_state, float((a-b).abs().max()))
            self.assertEqual(counts, [{'single_event_calls': 128, 'original_prefill_calls': 2}]*2)
            MEASUREMENTS.append(dict(dtype=str(dtype), events_per_stream=193, batch=3,
                                     max_logit_error=max_logit, max_state_error=max_state,
                                     all_five_head_choices_equal=True))

    def test_full_parameter_and_input_gradients(self):
        reference, candidate, _ = self.pair(torch.float64)
        reference.train(); candidate.train()
        x = torch.randn(2, 1, FEATURE_DIM, dtype=torch.float64,
                        generator=torch.Generator().manual_seed(90003), requires_grad=True)
        z = x.detach().clone().requires_grad_()
        left, state = reference(x)
        right, carried = candidate(z)
        def objective(logits, memory):
            return sum((index+1)*value.square().mean() for index, value in enumerate(logits.values())) + sum(value.square().mean() for value in flat_state(memory))
        objective(left, state).backward()
        objective(right, carried).backward()
        torch.testing.assert_close(x.grad, z.grad, atol=1e-10, rtol=1e-9)
        largest = 0.
        for (name, a), (other, b) in zip(reference.named_parameters(), candidate.named_parameters()):
            self.assertEqual(name, other)
            self.assertEqual(a.grad is None, b.grad is None)
            if a.grad is not None:
                torch.testing.assert_close(a.grad, b.grad, atol=1e-10, rtol=1e-9)
                largest = max(largest, float((a.grad-b.grad).abs().max()))
        MEASUREMENTS.append(dict(gradient_dtype='float64', max_parameter_gradient_error=largest,
                                 max_input_gradient_error=float((x.grad-z.grad).abs().max())))

    def test_binding_is_instance_local_and_rejects_rebinding(self):
        reference, candidate, _ = self.pair()
        self.assertNotEqual(reference.blocks[0].forward.__func__, candidate.blocks[0].forward.__func__)
        with self.assertRaises(ValueError):
            bind_single_event_decode(candidate)


if __name__ == '__main__':
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(FullControllerDecodeChecks))
    receipt = dict(passed=result.wasSuccessful(), tests=result.testsRun, checkpoint_sha256=CHECKPOINT_SHA256,
                   optimizer_updates=0, future_panel_observations_generated=0, cuda_execution=False,
                   task_capability_evaluation=False, measurements=MEASUREMENTS)
    (Path(__file__).parent/'DECODE_ADAPTER_CHECKS.json').write_text(json.dumps(receipt, indent=2)+'\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)
