"""CPU algebra checks; these do not compile, execute, or time the CUDA kernel."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import unittest

import torch
from torch.nn import functional as F

from reference import analytical_vjp, checkpointed_vjp, serial_forward, validate
from fused_forward import fused_forward

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ROWS = []


def fixture(batch, length, keys, values, seed, normalized=True):
    gen = torch.Generator().manual_seed(seed)
    k = torch.randn(batch, length, keys, generator=gen, dtype=torch.float64)
    if normalized:
        k = F.normalize(k, dim=-1)
    v = torch.randn(batch, length, values, generator=gen, dtype=torch.float64)
    q = torch.randn(batch, length, keys, generator=gen, dtype=torch.float64)
    beta = torch.rand(batch, length, generator=gen, dtype=torch.float64)
    if length > 1:
        beta[:, ::3] = 0
        beta[:, 1::3] = 1
    state = torch.randn(batch, keys, values, generator=gen, dtype=torch.float64)
    gy = torch.randn(batch, length, values, generator=gen, dtype=torch.float64)
    gs = torch.randn(batch, keys, values, generator=gen, dtype=torch.float64)
    return (k, v, q, beta, state), gy, gs


def load_native():
    path = ROOT/'recovered/evidence/cog040_native_sparse_impl/reference/cog040_lr_bridge/model.py'
    expected = 'eaf5ae7973957bc68330fe754a8aa6cdb1199189413fee6995aa749f809e75c8'
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise RuntimeError('Native reference bytes changed')
    spec = importlib.util.spec_from_file_location('cog009_native_reference', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.delta


class CandidateChecks(unittest.TestCase):
    def test_analytical_all_input_gradients(self):
        cases = [(1, 0, 3, 4), (2, 1, 3, 5), (1, 5, 1, 1),
                 (2, 7, 3, 5), (2, 33, 24, 32), (1, 65, 8, 7),
                 (2, 128, 24, 32)]
        for index, shape in enumerate(cases):
            inputs, gy, gs = fixture(*shape, 90090+index)
            originals = tuple(x.clone() for x in inputs)
            xs = tuple(x.detach().clone().requires_grad_() for x in inputs)
            y, final = serial_forward(*xs)
            objective = (y*gy).sum() + (final*gs).sum()
            expected = torch.autograd.grad(objective, xs, allow_unused=True)
            expected = tuple(torch.zeros_like(x) if g is None else g for x, g in zip(xs, expected))
            actual = analytical_vjp(*inputs, gy, gs)
            errors = {}
            for name, got, want in zip(('k', 'v', 'q', 'beta', 'initial'), actual, expected):
                torch.testing.assert_close(got, want, rtol=1e-10, atol=1e-10)
                errors[name] = float((got-want).abs().max()) if got.numel() else 0.
            for now, before in zip(inputs, originals):
                torch.testing.assert_close(now, before, rtol=0, atol=0)
            ROWS.append(dict(kind='analytical_vjp', shape=shape, gradient_max_abs=errors))

    def test_original_native_outputs_and_gradients(self):
        native = load_native()
        for index, shape in enumerate(((2, 1, 3, 5), (2, 33, 24, 32), (1, 97, 8, 7))):
            inputs, gy, gs = fixture(*shape, 90110+index)
            native_inputs = tuple(x.detach().clone().requires_grad_() for x in inputs)
            expected_y, expected_final = native(*native_inputs)
            expected_grads = torch.autograd.grad((expected_y*gy).sum()+(expected_final*gs).sum(), native_inputs)
            actual_y, actual_final = serial_forward(*inputs)
            actual_grads = analytical_vjp(*inputs, gy, gs)
            torch.testing.assert_close(actual_y, expected_y, rtol=1e-10, atol=1e-10)
            torch.testing.assert_close(actual_final, expected_final, rtol=1e-10, atol=1e-10)
            for got, want in zip(actual_grads, expected_grads):
                torch.testing.assert_close(got, want, rtol=1e-10, atol=1e-10)
            ROWS.append(dict(kind='original_native_parity', shape=shape,
                             output_max_abs=float((actual_y-expected_y).detach().abs().max()),
                             final_max_abs=float((actual_final-expected_final).detach().abs().max()),
                             gradient_max_abs=max(float((a-b).detach().abs().max()) for a, b in zip(actual_grads, expected_grads))))

    def test_directional_finite_difference_with_unnormalized_keys(self):
        inputs, gy, gs = fixture(2, 7, 3, 4, 90120, normalized=False)
        generator = torch.Generator().manual_seed(90121)
        directions = tuple(torch.randn(x.shape, dtype=x.dtype, generator=generator) for x in inputs)
        grads = analytical_vjp(*inputs, gy, gs)
        exact = sum((g*d).sum() for g, d in zip(grads, directions))
        step = 1e-6
        def objective(xs):
            y, state = serial_forward(*xs)
            return (y*gy).sum()+(state*gs).sum()
        numerical = (objective(tuple(x+step*d for x, d in zip(inputs, directions)))
                     - objective(tuple(x-step*d for x, d in zip(inputs, directions))))/(2*step)
        torch.testing.assert_close(numerical, exact, rtol=1e-7, atol=1e-7)
        ROWS.append(dict(kind='directional_finite_difference', analytical=float(exact),
                         numerical=float(numerical), absolute_error=float((exact-numerical).abs())))

    def test_zero_gate_keeps_gate_gradient(self):
        inputs, gy, gs = fixture(2, 1, 3, 4, 90130)
        inputs[3].zero_()
        grads = analytical_vjp(*inputs, gy, gs)
        self.assertEqual(float(grads[0].abs().max()), 0.)
        self.assertEqual(float(grads[1].abs().max()), 0.)
        self.assertGreater(float(grads[3].abs().max()), 1e-3)
        ROWS.append(dict(kind='zero_gate', gate_gradient_max_abs=float(grads[3].abs().max())))

    def test_checkpointed_backward_all_inputs_and_state_storage(self):
        for length in (0, 1, 7, 33, 65, 128):
            inputs, gy, gs = fixture(2, length, 24, 32, 90160+length)
            xs = tuple(x.detach().clone().requires_grad_() for x in inputs)
            y, state = serial_forward(*xs)
            expected = torch.autograd.grad((y*gy).sum()+(state*gs).sum(), xs, allow_unused=True)
            expected = tuple(torch.zeros_like(x) if g is None else g for x, g in zip(xs, expected))
            for chunk in (1, 7, 16, 32, 256):
                got, stats = checkpointed_vjp(*inputs, gy, gs, chunk=chunk)
                for a, b in zip(got, expected):
                    torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-10)
                count_bound = max(1, (length+chunk-1)//chunk)+min(length, chunk)
                self.assertLessEqual(stats['peak_checkpoint_and_recomputed_backing_count'], count_bound)
                self.assertLessEqual(stats['max_recomputed_new_states'], chunk)
                if length == 128 and chunk == 16:
                    self.assertLess(stats['peak_checkpoint_and_recomputed_backing_bytes'],
                                    stats['full_history_state_tensor_logical_bytes']/4)
                ROWS.append(dict(kind='checkpointed_vjp',
                                 gradient_max_abs=max(float((a-b).abs().max()) if a.numel() else 0.
                                                      for a, b in zip(got, expected)), **stats))

    def test_value_partition_is_exact_and_streaming_is_causal(self):
        inputs, _, _ = fixture(2, 65, 24, 37, 90140)
        k, v, q, beta, state = inputs
        full_y, full_final = serial_forward(*inputs)
        ys, finals = [], []
        for begin in range(0, v.shape[-1], 16):
            y, s = serial_forward(k, v[..., begin:begin+16], q, beta, state[..., begin:begin+16])
            ys.append(y); finals.append(s)
        torch.testing.assert_close(torch.cat(ys, -1), full_y, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(torch.cat(finals, -1), full_final, rtol=1e-12, atol=1e-12)
        first_y, first_s = serial_forward(k[:, :17], v[:, :17], q[:, :17], beta[:, :17], state)
        next_y, next_s = serial_forward(k[:, 17:], v[:, 17:], q[:, 17:], beta[:, 17:], first_s)
        torch.testing.assert_close(torch.cat((first_y, next_y), 1), full_y, rtol=0, atol=0)
        torch.testing.assert_close(next_s, full_final, rtol=0, atol=0)
        ROWS.append(dict(kind='value_partition_and_streaming', shape=list(k.shape), value_width=37,
                         value_tile=16, split_event=17, gpu_kernel_tested=False))

    def test_validation_and_inference_guard(self):
        inputs, _, _ = fixture(1, 1, 3, 4, 90150)
        with self.assertRaisesRegex(RuntimeError, 'Inference-only'):
            fused_forward(*inputs)
        with torch.no_grad(), self.assertRaisesRegex(RuntimeError, 'CUDA is required'):
            fused_forward(*inputs)
        with self.assertRaisesRegex(ValueError, 'cotangent shape'):
            analytical_vjp(*inputs, grad_y=torch.zeros(1, 2, 4, dtype=torch.float64))
        with self.assertRaisesRegex(ValueError, 'initial'):
            validate(*inputs[:-1], inputs[-1][:, :-1])


if __name__ == '__main__':
    torch.set_num_threads(1)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(CandidateChecks)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    report = dict(passed=result.wasSuccessful(), tests_run=result.testsRun,
                  checks=ROWS, runtime=dict(torch=torch.__version__, device='CPU', dtype='float64'),
                  optimizer_updates=0, scientific_model_fits=0,
                  cuda_kernel_compiled=False, cuda_kernel_executed=False,
                  gpu_performance_measured=False,
                  claims='CPU recurrence and analytical derivative verification only')
    (HERE/'CPU_CHECKS.json').write_text(json.dumps(report, indent=2)+'\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)
