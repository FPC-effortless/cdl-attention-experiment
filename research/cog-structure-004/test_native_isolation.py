"""CPU harness regression tests; these do not admit CUDA or a COG model."""

import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import torch
from torch import nn

import native_isolation as diagnostic


class TinyScanBlock(nn.Module):
    def forward(self, z, a, state):
        return diagnostic.rt.scalar_scan(z, a, state)


class TinyHarnessModel(nn.Module):
    """Small CPU-only fixture, not any of the frozen experimental arms."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([0.4, -0.6]))
        self.gate = nn.Parameter(torch.tensor([0.1, -0.2]))
        self.initial = nn.Parameter(torch.tensor([0.3, -0.1]))
        self.blocks = nn.ModuleList([TinyScanBlock()])

    def forward(self, x):
        z = x * self.weight
        a = self.gate.sigmoid().expand_as(z)
        state = self.initial.expand(x.shape[0], -1)
        return self.blocks[0](z, a, state)


def tiny_update(model, optimizer, xy):
    """Exercise diagnostic bookkeeping without CUDA or a language-model fit."""
    x, target, terminal_scale = xy
    optimizer.zero_grad(set_to_none=True)
    y, last = model(x)
    loss = (y - target).square().mean() + terminal_scale * last.square().sum()
    loss.backward()
    gradients = {name: diagnostic.pf.cpu_tree(p.grad)
                 for name, p in model.named_parameters()}
    optimizer.step()
    return {'logits': diagnostic.pf.cpu_tree(y),
            'state': diagnostic.pf.cpu_tree(last),
            'loss': diagnostic.pf.cpu_tree(loss),
            'grads': gradients,
            'weights': diagnostic.pf.cpu_tree(model.state_dict()),
            'optimizer': diagnostic.pf.cpu_tree(optimizer.state_dict())}


class NativeIsolationHarnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        self.args = SimpleNamespace(lr=1e-4)
        self.x = torch.tensor([[[1., -2.], [0.5, 3.], [-1., 0.2]],
                               [[0.2, 1.], [-0.8, 2.], [1.5, -0.3]]])
        self.target = self.x * 0.07

    def assert_tree_exact(self, actual, expected):
        checks = {}
        diagnostic.pf.compare(actual, expected, 'harness', checks, 0., 0.)
        self.assertTrue(all(row['pass'] for row in checks.values()), checks)

    def make_trace(self, instrument=True, terminal_scale=0.):
        model = TinyHarnessModel()
        optimizer = diagnostic.pf.optimizer(model, self.args)
        with mock.patch.object(diagnostic.pf, 'update', side_effect=tiny_update):
            trace = diagnostic.trace_update(
                self.args, (self.x, self.target, terminal_scale),
                diagnostic.rt.scalar_scan, True, 0, model, optimizer,
                instrument=instrument)
        return trace, model

    def test_global_scan_restored_when_model_creation_fails(self):
        original = diagnostic.rt.scalar_scan
        with mock.patch.object(diagnostic.pf, 'make', side_effect=RuntimeError('construction failed')):
            with self.assertRaisesRegex(RuntimeError, 'construction failed'):
                diagnostic.trace_update(self.args, None, original, True, 0)
        self.assertIs(diagnostic.rt.scalar_scan, original)

    def test_global_scan_and_hooks_restored_when_update_fails(self):
        original = diagnostic.rt.scalar_scan
        model = TinyHarnessModel()
        optimizer = diagnostic.pf.optimizer(model, self.args)
        with mock.patch.object(diagnostic.pf, 'update', side_effect=RuntimeError('update failed')):
            with self.assertRaisesRegex(RuntimeError, 'update failed'):
                diagnostic.trace_update(self.args, None, original, True, 0,
                                        model, optimizer)
        self.assertIs(diagnostic.rt.scalar_scan, original)
        self.assertFalse(model.blocks[0]._forward_hooks)

    def test_instrumentation_preserves_exact_cpu_update(self):
        traced, traced_model = self.make_trace(instrument=True, terminal_scale=0.7)
        plain, plain_model = self.make_trace(instrument=False, terminal_scale=0.7)
        comparison = diagnostic.contrast(traced, plain, probes=False)
        self.assertTrue(comparison['exact_update']['pass'])
        self.assertTrue(comparison['parity']['pass'])
        self.assertEqual(len(traced['scans']), 1)
        self.assertEqual(len(plain['scans']), 0)
        self.assertFalse(traced_model.blocks[0]._forward_hooks)
        self.assertFalse(plain_model.blocks[0]._forward_hooks)

    def test_capture_keeps_sequence_and_terminal_cotangents_independent(self):
        trace, _ = self.make_trace(terminal_scale=0.7)
        saved = trace['selected']
        # The loss sends these DIRECT cotangents to the two public outputs.
        # A hook on their shared internal ancestor would add dlast into dy,
        # then replay would count that terminal contribution a second time.
        y = trace['one']['logits']
        last = trace['one']['state']
        independent_y = y.clone().requires_grad_()
        independent_last = last.clone().requires_grad_()
        independent_loss = ((independent_y - self.target).square().mean()
                            + 0.7 * independent_last.square().sum())
        expected_dy, expected_dlast = torch.autograd.grad(
            independent_loss, (independent_y, independent_last))
        torch.testing.assert_close(saved['dy'], expected_dy, atol=0, rtol=0)
        torch.testing.assert_close(saved['dlast'], expected_dlast, atol=0, rtol=0)
        self.assertTrue(saved['terminal_cotangent_used'])

    def test_exact_repeat_detects_a_difference_inside_ordinary_tolerance(self):
        trace, _ = self.make_trace()
        changed = copy.deepcopy(trace)
        changed['one']['logits'][0, 0, 0] += 1e-7
        comparison = diagnostic.contrast(trace, changed)
        self.assertTrue(comparison['parity']['pass'])
        self.assertFalse(comparison['exact_update']['pass'])

    def test_second_update_replay_restores_moments_and_does_not_mutate_input(self):
        model = TinyHarnessModel()
        optimizer = diagnostic.pf.optimizer(model, self.args)
        tiny_update(model, optimizer, (self.x, self.target, 0.7))
        before = diagnostic.pf.cpu_tree(model.state_dict())
        moments = diagnostic.pf.cpu_tree(optimizer.state_dict())
        moments_copy = copy.deepcopy(moments)
        names = [name for name, _ in model.named_parameters()]
        expected = tiny_update(model, optimizer, (-self.x, self.target * 2, 0.2))
        self.assertTrue(moments['state'])
        self.assertTrue(any(slot['exp_avg'].abs().max() > 0
                            for slot in moments['state'].values()))
        with mock.patch.object(diagnostic.pf, 'make', side_effect=lambda args: TinyHarnessModel()), \
                mock.patch.object(torch.cuda, 'synchronize'):
            replay = diagnostic.optimizer_replay(self.args, before, expected['grads'],
                                                  moments, names)
            fresh = diagnostic.optimizer_replay(self.args, before, expected['grads'],
                                                 names=names)
        self.assert_tree_exact(replay, {k: expected[k] for k in ('weights', 'optimizer')})
        self.assert_tree_exact(moments, moments_copy)
        self.assertTrue(any(not torch.equal(replay['weights'][k], fresh['weights'][k])
                            for k in replay['weights']))

    def test_optimizer_replay_rejects_reordered_parameter_names(self):
        model = TinyHarnessModel()
        names = [name for name, _ in model.named_parameters()]
        with mock.patch.object(diagnostic.pf, 'make', side_effect=lambda args: TinyHarnessModel()):
            with self.assertRaisesRegex(ValueError, 'parameter order'):
                diagnostic.optimizer_replay(self.args, model.state_dict(), {},
                                             names=list(reversed(names)))

    def test_plain_control_replays_a_second_update_from_the_same_state(self):
        model = TinyHarnessModel()
        optimizer = diagnostic.pf.optimizer(model, self.args)
        tiny_update(model, optimizer, (self.x, self.target, 0.7))
        next_batch = (-self.x, self.target * 2, 0.2)
        with mock.patch.object(diagnostic.pf, 'update', side_effect=tiny_update):
            traced = diagnostic.trace_update(
                self.args, next_batch, diagnostic.rt.scalar_scan, True, 0,
                model, optimizer)
            with mock.patch.object(diagnostic.pf, 'make', side_effect=lambda args: TinyHarnessModel()):
                control = diagnostic.instrumentation_control(
                    self.args, next_batch, diagnostic.rt.scalar_scan, traced)
        self.assertTrue(traced['optimizer_before']['state'])
        self.assertTrue(control['pass'], control)

    def test_no_cuda_writes_failure_receipt_in_new_output_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'new' / 'nested' / 'failure.json'
            argv = ['native_isolation.py', '--validation-jsonl', 'not-opened.jsonl',
                    '--output', str(output)]
            with mock.patch.object(sys, 'argv', argv), \
                    mock.patch.object(torch.cuda, 'is_available', return_value=False):
                code = diagnostic.main()
            receipt = json.loads(output.read_text())
        self.assertEqual(code, 1)
        self.assertEqual(receipt['status'], 'failed')
        self.assertFalse(receipt['qualification_passed'])
        self.assertIn('CUDA required', receipt['error'])
        self.assertEqual(receipt['tolerances'], [1e-5, 1e-3, 1e-7, 5e-3])

    def test_near_tie_prediction_report_preserves_signed_margins(self):
        eager = torch.tensor([[[0.1, 0.1000002, -1.], [0.2, 0.8, 0.1]]])
        other = torch.tensor([[[0.1000003, 0.1, -1.], [0.2, 0.8, 0.1]]])
        report = diagnostic.top_margins(eager, other)
        self.assertEqual(report['positions'], 2)
        self.assertEqual(report['mismatches'], 1)
        row = report['details'][0]
        self.assertEqual((row['eager_byte'], row['other_byte']), (1, 0))
        self.assertGreater(row['eager_margin'], 0)
        self.assertGreater(row['other_margin'], 0)
        self.assertAlmostEqual(row['max_logit_error'], float((eager - other).abs().max()))

    def test_failed_delta_details_count_elements_and_gradient_signs(self):
        def trace(gradients, delta):
            return {'initial': {'p': torch.zeros(3)},
                    'one': {'logits': torch.tensor([[[0., 1.]]]),
                            'state': None, 'loss': torch.tensor(1.),
                            'grads': {'p': torch.tensor(gradients)},
                            'weights': {'p': torch.tensor(delta)}, 'optimizer': {}},
                    'scans': [], 'layers': {}}
        eager = trace([1e-10, 1e-8, -1e-9], [1e-4, 1e-4, 1e-4])
        other = trace([-1e-10, 2e-8, -2e-9], [-1e-4, 0., 1e-4])
        detail = diagnostic.contrast(eager, other)['gradient_detail']['p']
        self.assertEqual(detail['elements'], 3)
        self.assertEqual(detail['failed_delta_elements'], 2)
        self.assertEqual(detail['gradient_sign_reversals'], 1)
        self.assertEqual(detail['either_gradient_abs_le_adam_eps'], 2)
        self.assertEqual({row['flat_index'] for row in detail['examples']}, {0, 1})
        self.assertGreater(detail['max_update_difference'], 1e-4)


if __name__ == '__main__':
    unittest.main(verbosity=2)
