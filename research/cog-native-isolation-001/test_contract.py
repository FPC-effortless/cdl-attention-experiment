"""Fail-closed launcher tests. These are not GPU numerical measurements."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('isolate',Path(__file__).with_name('isolate.py'))
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)


class ContractTests(unittest.TestCase):
    def test_verified_sources(self):
        self.assertEqual(mod.verify_sources()['original_commit'],
                         '5aa6f843b9bf296df78eb5eb9c24b4c755ce4680')

    def test_modified_dependency_rejected(self):
        with patch.object(mod,'digest',return_value='0'*64):
            with self.assertRaisesRegex(ValueError,'Frozen source changed'):
                mod.verify_sources()

    def test_overwrite_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=SimpleNamespace(wall_seconds=1200,output=Path(tmp))
            with self.assertRaises(FileExistsError):mod.campaign(args)

    def test_budget_invalid_before_output_created(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'run'
            with self.assertRaises(ValueError):
                mod.campaign(SimpleNamespace(wall_seconds=1201,output=p))
            self.assertFalse(p.exists())

    def test_worker_failure_never_admits_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'run'
            args=SimpleNamespace(wall_seconds=10,output=out,strict=False,
                                 validation_jsonl=Path(tmp)/'absent.jsonl')
            with patch.object(mod.subprocess,'Popen',side_effect=RuntimeError('injected launch failure')):
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(mod.campaign(args),1)
            receipt=json.loads((out/'CAMPAIGN.json').read_text())
            self.assertEqual(receipt['status'],'incomplete')
            self.assertFalse(receipt['qualification_passed'])
            self.assertFalse(receipt['full_training_started'])


if __name__=='__main__':unittest.main()
