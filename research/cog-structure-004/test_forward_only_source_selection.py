"""Regressions for safe-path/PYTHONPATH collisions in the production worker."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


WORKER = Path(__file__).with_name('forward_only_worker.py').resolve()
MODULES = ('native_isolation', 'forward_only_policy', 'preflight', 'runtime',
           'structure', 'scan_oracle', 'tensor_capture', 'structure_parent')


class SourceSelectionTests(unittest.TestCase):
    def environment(self, directory):
        shadow = directory / 'ambient_modules'
        shadow.mkdir()
        marker = directory / 'shadow_executed'
        for name in MODULES:
            (shadow / (name + '.py')).write_text(
                'from pathlib import Path\nPath(' + repr(str(marker)) + ').write_text("executed")\n'
                'raise RuntimeError("SHADOW_PROJECT_MODULE_EXECUTED")\n')
        env = dict(os.environ, PYTHONSAFEPATH='1', PYTHONPATH=str(shadow),
                   OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
        return shadow, marker, env

    def test_actual_worker_resolves_all_pinned_sources_with_safe_path_and_shadow_cwd(self):
        with tempfile.TemporaryDirectory(prefix='cog-source-selection-') as temporary:
            root = Path(temporary)
            shadow, marker, env = self.environment(root)
            report_path = root / 'source-check.json'
            result = subprocess.run([sys.executable, str(WORKER), '--kind', 'source_check',
                                     '--output', str(report_path)],
                                    cwd=shadow, env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(marker.exists(), 'An ambient project module was executed')
            report = json.loads(report_path.read_text())
            self.assertEqual(report['status'], 'source_check_complete')
            self.assertFalse(report['gpu_execution_performed'])
            self.assertTrue(report['source_imports']['python_safe_path'])
            self.assertFalse(report['source_imports']['safe_path_setting_changed'])
            origins = report['source_imports']['modules']
            self.assertEqual(set(origins), set(MODULES))
            self.assertTrue(all(row['matches_pinned_source'] is True for row in origins.values()))
            self.assertEqual(Path(origins['native_isolation']['file']), WORKER.with_name('native_isolation.py'))
            self.assertEqual(Path(origins['forward_only_policy']['file']), WORKER.with_name('forward_only_policy.py'))
            self.assertTrue(all(not Path(row['file']).is_relative_to(shadow) for row in origins.values()))

    def test_actual_worker_rejects_conflicting_preloaded_project_module(self):
        with tempfile.TemporaryDirectory(prefix='cog-source-cache-') as temporary:
            root = Path(temporary)
            shadow, marker, env = self.environment(root)
            report_path = root / 'source-check.json'
            code = (
                'import runpy,sys,types\n'
                'module=types.ModuleType("native_isolation")\n'
                'module.__file__=' + repr(str(shadow / 'native_isolation.py')) + '\n'
                'sys.modules["native_isolation"]=module\n'
                'sys.argv=' + repr([str(WORKER), '--kind', 'source_check', '--output', str(report_path)]) + '\n'
                'runpy.run_path(' + repr(str(WORKER)) + ',run_name="__main__")\n')
            result = subprocess.run([sys.executable, '-c', code], cwd=shadow, env=env,
                                    capture_output=True, text=True, timeout=30)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Conflicting preloaded project module: native_isolation', result.stderr)
            self.assertFalse(marker.exists())
            self.assertFalse(report_path.exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
