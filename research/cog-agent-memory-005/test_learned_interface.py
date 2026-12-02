"""Engineering checks only: no optimizer updates or learned-task claims."""
import json
import hashlib
import os
from pathlib import Path
import sys
import unittest

import torch
from learned_interface import IndexedControlHeads, InterfaceConfig, detach_carried_state


class InterfaceChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(50301)
        torch.set_num_threads(2)
        self.config = InterfaceConfig(native_width=8, observable_width=3,
                                      owner_candidates=3, owner_feature_width=2,
                                      field_count=4, payload_candidates=2,
                                      payload_feature_width=2, hidden_width=12)
        self.model = IndexedControlHeads(self.config).double()
        self.native = torch.randn(2, 3, 8, dtype=torch.float64, requires_grad=True)
        self.observed = torch.randn(2, 3, 3, dtype=torch.float64)
        self.owner = torch.randn(2, 3, 3, 2, dtype=torch.float64)
        self.payload = torch.randn(2, 3, 2, 2, dtype=torch.float64)

    def logits(self):
        return self.model(self.native, self.observed, self.owner, self.payload)

    def test_supervised_gradients_reach_native_and_each_active_head(self):
        logits = self.logits()
        targets = {k: torch.zeros(v.shape[:-1], dtype=torch.int64) for k, v in logits.items()}
        loss, pieces = self.model.supervised_loss(logits, targets)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertGreater(self.native.grad.abs().sum().item(), 0)
        for name, head in self.model.heads.items():
            self.assertGreater(head.weight.grad.abs().sum().item(), 0, name)
        self.assertEqual(set(pieces), set(logits))

    def test_inapplicable_head_does_not_get_fake_credit(self):
        logits = self.logits()
        targets = {k: torch.zeros(v.shape[:-1], dtype=torch.int64) for k, v in logits.items()}
        targets['payload_choice'].fill_(-100)
        loss, pieces = self.model.supervised_loss(logits, targets)
        loss.backward()
        self.assertEqual(pieces['payload_choice'].item(), 0)
        self.assertEqual(self.model.heads['payload_choice'].weight.grad.abs().sum().item(), 0)
        self.assertGreater(self.model.heads['operation'].weight.grad.abs().sum().item(), 0)

    def test_greedy_selection_uses_only_visible_candidates(self):
        logits = self.logits()
        mask = torch.zeros_like(logits['owner_choice'], dtype=torch.bool)
        mask[..., 1] = True
        choices = self.model.greedy_decisions(logits, {'owner_choice': mask})
        self.assertTrue((choices['owner_choice'] == 1).all())
        self.assertFalse(choices['owner_choice'].requires_grad)
        with self.assertRaises(ValueError):
            self.model.greedy_decisions(logits, {'owner_choice': torch.zeros_like(mask)})

    def test_graph_cut_keeps_values_but_removes_credit(self):
        carried = ([self.native * 2], self.native[:, -1])
        detached = detach_carried_state(carried)
        for old, new in [(carried[0][0], detached[0][0]), (carried[1], detached[1])]:
            self.assertTrue(torch.equal(old, new))
            self.assertFalse(new.requires_grad)
            self.assertEqual(old.data_ptr(), new.data_ptr())

    def test_bad_schema_or_labels_are_rejected(self):
        with self.assertRaises(ValueError):
            self.model(self.native, self.observed, self.owner[..., :1], self.payload)
        logits = self.logits()
        with self.assertRaises(ValueError):
            self.model.supervised_loss(logits, {})

    def test_native_cog_carried_chunk_bridge_without_updates(self):
        root = Path(__file__).resolve().parent.parent
        reference = Path(os.environ.get('COG005_REFERENCE_DIR',
                         str(root / 'recovered/evidence/cog040_native_sparse_impl'))).expanduser().resolve()
        checkpoint_path = Path(os.environ.get('COG005_CHECKPOINT',
                               str(root / 'cog003_followup/output/cog-memory-compare-003/fits/original-9401.resume.pt'))).expanduser().resolve()
        expected = '33b92ca5f740d9f5359af4c2676b26dbd63a42a03920c51a16f6b7ca09f7347f'
        with checkpoint_path.open('rb') as handle:
            observed = hashlib.file_digest(handle, 'sha256').hexdigest()
        self.assertEqual(observed, expected)
        sys.path.insert(0, str(reference))
        from checkpoint_adapter import build_reference, hidden
        cog = build_reference()
        state_dict = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        cog.load_state_dict(state_dict['model'], strict=True)
        cog.train()
        head = IndexedControlHeads()
        # Engineering tokens and candidate features, not task-training samples.
        ids = torch.randint(0, 256, (2, 16))
        _, carried = hidden(cog, ids[:, :8])
        boundary_fast = carried[0][0][0]
        boundary_fast.retain_grad()
        last, final = hidden(cog, ids[:, 8:], state=carried)
        logits = head(last[:, -1], torch.randn(2, 16),
                      torch.randn(2, 4, 8), torch.randn(2, 4, 4))
        targets = {name: torch.zeros(2, dtype=torch.int64) for name in logits}
        loss, _ = head.supervised_loss(logits, targets)
        loss.backward()
        boundary_gradient = float(boundary_fast.grad.abs().sum())
        native_gradient = sum(float(p.grad.abs().sum()) for p in cog.parameters() if p.grad is not None)
        self.assertGreater(boundary_gradient, 0)
        self.assertGreater(native_gradient, 0)
        # No graph reset: compare the carried result with one continuous call.
        with torch.no_grad():
            complete, _ = hidden(cog, ids)
        error = float((complete[:, 8:] - last.detach()).abs().max())
        self.assertLess(error, 2e-5)
        report = {
            'status': 'passed', 'checkpoint_sha256': observed,
            'native_parameters': sum(p.numel() for p in cog.parameters()),
            'interface_parameters': sum(p.numel() for p in head.parameters()),
            'chunk_lengths': [8, 8], 'batch': 2,
            'carried_first_layer_fast_state_gradient_abs_sum': boundary_gradient,
            'native_parameter_gradient_abs_sum': native_gradient,
            'chunk_vs_continuous_hidden_max_abs_error': error,
            'optimizer_updates': 0, 'task_accuracy_measured': False,
            'input_kind': 'random finite engineering tokens and supplied candidate features',
            'limits': 'Proves tensor/state/gradient connection only; no event schema, record adapter or closed-loop rollout is integrated.',
        }
        Path(__file__).with_name('COG_INTERFACE_BRIDGE_CHECK.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(InterfaceChecks))
    model = IndexedControlHeads()
    receipt = {
        'status': 'passed' if result.wasSuccessful() else 'failed',
        'test_methods': result.testsRun,
        'torch': str(torch.__version__), 'device': 'cpu', 'threads': 2,
        'default_interface_parameters': sum(p.numel() for p in model.parameters()),
        'persistent_recurrent_state_in_interface_head_bytes': 0,
        'native_cog_and_record_state_excluded_from_that_head_only_count': True,
        'optimizer_updates': 0, 'learned_accuracy_measured': False,
        'source_of_inputs': 'random finite engineering fixtures, not training examples',
    }
    Path(__file__).with_name('LEARNED_INTERFACE_CHECKS.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))
    raise SystemExit(0 if result.wasSuccessful() else 1)
