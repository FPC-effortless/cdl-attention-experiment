"""CPU-only policy/launcher tests; no compiler or CUDA execution is performed."""

import copy
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import torch

import native_isolation as diagnostic
import qualify_compiler as qualifier
import run_diagnostic as launcher


class CompilerPolicyTests(unittest.TestCase):
    def test_default_compile_retains_original_call_without_options(self):
        function = diagnostic.rt.scalar_scan
        compiled = object()
        with mock.patch.object(torch, 'compile', return_value=compiled) as compiler:
            self.assertIs(diagnostic.compile_scan(), compiled)
            compiler.assert_called_once_with(function, fullgraph=True)
        self.assertIs(diagnostic.rt.scalar_scan, function)

    def test_explicit_controls_pass_only_their_declared_overrides(self):
        with mock.patch.object(torch, 'compile', return_value=object()) as compiler:
            diagnostic.compile_scan('no_contraction')
            compiler.assert_called_once_with(
                diagnostic.rt.scalar_scan, fullgraph=True,
                options={'emulate_precision_casts': True})
            compiler.reset_mock()
            diagnostic.compile_scan('aot_eager')
            compiler.assert_called_once_with(
                diagnostic.rt.scalar_scan, backend='aot_eager', fullgraph=True)
            compiler.reset_mock()
            with self.assertRaisesRegex(ValueError, 'Unknown compiler mode'):
                diagnostic.compile_scan('unregistered-policy')
            compiler.assert_not_called()

    def test_failed_explicit_compiler_control_does_not_fall_back(self):
        with mock.patch.object(torch, 'compile', side_effect=RuntimeError('compile failed')) as compiler:
            with self.assertRaisesRegex(RuntimeError, 'compile failed'):
                diagnostic.compile_scan('no_contraction')
            self.assertEqual(compiler.call_count, 1)
            self.assertEqual(compiler.call_args.kwargs['options'],
                             {'emulate_precision_casts': True})

    def test_qualification_wraps_every_scan_compile_and_preserves_exact_gate_arguments(self):
        with tempfile.TemporaryDirectory() as temporary:
            validation = Path(temporary) / 'pinned.jsonl'
            output = Path(temporary) / 'gate.json'
            original_argv = ['qualify_compiler.py', '--validation-jsonl', str(validation),
                             '--output', str(output)]
            observed = {}

            def fake_gate():
                observed['argv'] = list(sys.argv)
                # These are the two compilation calls in the untouched gate.
                torch.compile(qualifier.pf.rt.scalar_scan, fullgraph=True)
                torch.compile(qualifier.pf.rt.paired_scan, fullgraph=True)
                return 0

            with mock.patch.object(sys, 'argv', original_argv), \
                    mock.patch.object(torch, 'compile', return_value=object()) as compiler, \
                    mock.patch.object(qualifier.pf, 'main', side_effect=fake_gate):
                self.assertEqual(qualifier.main(), 0)
                self.assertIs(sys.argv, original_argv)
                self.assertIs(torch.compile, compiler)
                self.assertEqual(compiler.call_args_list, [
                    mock.call(qualifier.pf.rt.scalar_scan, fullgraph=True,
                              options={'emulate_precision_casts': True}),
                    mock.call(qualifier.pf.rt.paired_scan, fullgraph=True,
                              options={'emulate_precision_casts': True}),
                ])
            expected = [str(qualifier.pf.__file__), '--arm', 'native', '--gain', '0',
                        '--validation-jsonl', str(validation), '--sha256', diagnostic.CORPUS,
                        '--corpus-revision', diagnostic.REVISION,
                        '--batch', '4', '--length', '2048', '--seed', '9301',
                        '--lr', '0.0001', '--atol', '0.00001', '--rtol', '0.001',
                        '--delta-atol', '0.0000001', '--delta-rtol', '0.005',
                        '--output', str(output)]
            self.assertEqual(observed['argv'], expected)
            policy = json.loads(output.with_suffix('.compiler-policy.json').read_text())
            self.assertEqual(policy['torch_compile_options'], {'emulate_precision_casts': True})
            self.assertEqual(policy['gate_source_sha256'],
                             qualifier.pf.digest(Path(qualifier.pf.__file__)))
            self.assertEqual(policy['wrapper_source_sha256'],
                             qualifier.pf.digest(Path(qualifier.__file__)))

    def test_qualification_restores_globals_after_gate_exception(self):
        with tempfile.TemporaryDirectory() as temporary:
            argv = ['qualify_compiler.py', '--validation-jsonl', 'unused.jsonl',
                    '--output', str(Path(temporary) / 'exception.json')]
            with mock.patch.object(sys, 'argv', argv), \
                    mock.patch.object(torch, 'compile', return_value=object()) as compiler, \
                    mock.patch.object(qualifier.pf, 'main', side_effect=RuntimeError('gate failed')):
                with self.assertRaisesRegex(RuntimeError, 'gate failed'):
                    qualifier.main()
                self.assertIs(torch.compile, compiler)
                self.assertIs(sys.argv, argv)
                compiler.assert_not_called()

    def test_qualification_rejects_existing_override_and_never_retries_default(self):
        for cause in ('existing_override', 'compiler_exception'):
            with self.subTest(cause=cause), tempfile.TemporaryDirectory() as temporary:
                argv = ['qualify_compiler.py', '--validation-jsonl', 'unused.jsonl',
                        '--output', str(Path(temporary) / 'failure.json')]

                def fake_gate():
                    kwargs = {'fullgraph': True}
                    if cause == 'existing_override':
                        kwargs['options'] = {'unapproved_setting': True}
                    return torch.compile(qualifier.pf.rt.scalar_scan, **kwargs)

                with mock.patch.object(sys, 'argv', argv), \
                        mock.patch.object(torch, 'compile', side_effect=RuntimeError('compiler failure')) as compiler, \
                        mock.patch.object(qualifier.pf, 'main', side_effect=fake_gate):
                    with self.assertRaisesRegex((ValueError, RuntimeError),
                                                'Unexpected existing compiler override|compiler failure'):
                        qualifier.main()
                    self.assertIs(torch.compile, compiler)
                    self.assertIs(sys.argv, argv)
                    self.assertEqual(compiler.call_count, 0 if cause == 'existing_override' else 1)


class LauncherPolicyTests(unittest.TestCase):
    @staticmethod
    def candidate():
        return {'status': 'diagnostic_complete', 'native_two_update_parity': True,
                'eager_exact_repeatability': True, 'identical_gradient_replay_exact': True,
                'steps': {str(step): {'instrumentation_eager': {'pass': True},
                                      'instrumentation_compiled': {'pass': True}}
                          for step in (1, 2)}}

    def run_launcher(self, candidate=None, flag=False, gpu='Tesla T4', extra=()):
        """Mock worker receipts without pretending to run any numerical work."""
        calls = []
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            corpus = root / 'fixture.jsonl'
            corpus.write_text('CPU test fixture only; not research data\n')
            output = root / 'reports'
            argv = ['run_diagnostic.py', '--validation-jsonl', str(corpus),
                    '--output-dir', str(output), '--wall-seconds', '1200']
            if flag:
                argv.append('--test-contraction-control')
            argv.extend(extra)
            actual_sha = launcher.sha

            def fixture_sha(path):
                return diagnostic.CORPUS if path == corpus else actual_sha(path)

            def fake_run(command, **kwargs):
                calls.append({'command': list(command), 'environment': dict(kwargs['env'])})
                report = Path(command[command.index('--output') + 1])
                if report.stem == 'native_no_contraction':
                    data = copy.deepcopy(candidate if candidate is not None else self.candidate())
                elif Path(command[1]).name == 'qualify_compiler.py':
                    data = {'status': 'pass'}
                else:
                    data = {'status': 'diagnostic_complete'}
                report.write_text(json.dumps(data))
                kwargs['stdout'].write(b'CPU harness mocked worker; no CUDA execution\n')
                return type('Result', (), {'returncode': 0})()

            hardware = json.dumps({'torch': '2.11.0+cu130', 'gpu': gpu})
            with mock.patch.object(sys, 'argv', argv), \
                    mock.patch.object(launcher, 'sha', side_effect=fixture_sha), \
                    mock.patch.object(launcher.subprocess, 'check_output', return_value=hardware), \
                    mock.patch.object(launcher.subprocess, 'run', side_effect=fake_run), \
                    redirect_stdout(io.StringIO()):
                code = launcher.main()
            receipt = json.loads((output / 'CAMPAIGN.json').read_text())
        return code, receipt, calls

    def test_no_gpu_refuses_default_and_explicit_control_without_worker_fallback(self):
        for flag in (False, True):
            with self.subTest(contraction_flag=flag):
                code, receipt, calls = self.run_launcher(flag=flag, gpu=None)
                self.assertEqual(code, 1)
                self.assertEqual(receipt['status'], 'failed')
                self.assertEqual(calls, [])
                self.assertFalse(receipt['qualification_passed'])
                self.assertFalse(receipt['original_t4_workload_executed'])

    def test_default_campaign_keeps_baseline_and_does_not_launch_candidate_gate(self):
        code, receipt, calls = self.run_launcher()
        self.assertEqual(code, 0)
        self.assertEqual([Path(c['command'][-1]).stem for c in calls],
                         ['native_isolation', 'scan_replay_step1', 'scan_replay_step2'])
        self.assertFalse(any('--compiler-mode' in c['command'] for c in calls))
        self.assertFalse(any(Path(c['command'][1]).name == 'qualify_compiler.py' for c in calls))
        self.assertNotIn('candidate_native_gate_pass', receipt)
        self.assertFalse(receipt['qualification_passed'])
        self.assertTrue(receipt['original_t4_workload_executed'])
        self.assertEqual(len({c['environment']['TORCHINDUCTOR_CACHE_DIR'] for c in calls}), 3)
        for call in calls:
            environment = call['environment']
            self.assertEqual(environment['CUBLAS_WORKSPACE_CONFIG'], ':4096:8')
            self.assertEqual(environment['OMP_NUM_THREADS'], '2')
            self.assertEqual(environment['MKL_NUM_THREADS'], '2')

    def test_explicit_candidate_runs_after_baseline_and_only_then_unchanged_gate(self):
        code, receipt, calls = self.run_launcher(flag=True)
        self.assertEqual(code, 0)
        self.assertEqual([Path(c['command'][-1]).stem for c in calls],
                         ['native_isolation', 'scan_replay_step1', 'scan_replay_step2',
                          'native_no_contraction', 'native_candidate_gate'])
        self.assertNotIn('--compiler-mode', calls[0]['command'])
        candidate_command = calls[3]['command']
        self.assertEqual(candidate_command[candidate_command.index('--compiler-mode') + 1],
                         'no_contraction')
        self.assertEqual(Path(calls[4]['command'][1]).name, 'qualify_compiler.py')
        self.assertTrue(receipt['candidate_diagnostic_pass'])
        self.assertTrue(receipt['candidate_native_gate_pass'])
        self.assertFalse(receipt['qualification_passed'])

    def test_failed_candidate_parity_never_launches_full_native_gate(self):
        candidate = self.candidate()
        candidate['native_two_update_parity'] = False
        _, receipt, calls = self.run_launcher(candidate=candidate, flag=True)
        self.assertFalse(receipt['candidate_diagnostic_pass'])
        self.assertFalse(receipt['candidate_native_gate_pass'])
        self.assertEqual(len(calls), 4)

    def test_incomplete_or_truthy_nonboolean_candidate_cannot_qualify(self):
        examples = []
        for keys in ((), ('1',), ('1', '2', '3')):
            candidate = self.candidate()
            candidate['steps'] = {key: copy.deepcopy(self.candidate()['steps']['1']) for key in keys}
            examples.append(candidate)
        candidate = self.candidate()
        candidate['native_two_update_parity'] = 'true'
        examples.append(candidate)
        candidate = self.candidate()
        candidate['steps']['2']['instrumentation_eager']['pass'] = 1
        examples.append(candidate)
        for index, candidate in enumerate(examples):
            with self.subTest(case=index):
                _, receipt, calls = self.run_launcher(candidate=candidate, flag=True)
                self.assertFalse(receipt.get('candidate_native_gate_pass', False))
                self.assertFalse(any(Path(c['command'][1]).name == 'qualify_compiler.py'
                                     for c in calls))

    def test_admission_helper_requires_each_exact_replay_and_both_instrumentation_flags(self):
        self.assertTrue(launcher.candidate_admissible(self.candidate()))
        for key in ('native_two_update_parity', 'eager_exact_repeatability',
                    'identical_gradient_replay_exact'):
            for value in (False, 1, 'true', None):
                with self.subTest(flag=key, value=value):
                    candidate = self.candidate()
                    candidate[key] = value
                    self.assertFalse(launcher.candidate_admissible(candidate))
        for step in ('1', '2'):
            for key in ('instrumentation_eager', 'instrumentation_compiled'):
                with self.subTest(step=step, instrumentation=key):
                    candidate = self.candidate()
                    del candidate['steps'][step][key]
                    self.assertFalse(launcher.candidate_admissible(candidate))


if __name__ == '__main__':
    unittest.main(verbosity=2)
