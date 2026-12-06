"""Focused local tests. No provider access, credentials, GPU probe, or inference."""
import ast
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import zipfile

HERE = Path(__file__).resolve().parent
tree = ast.parse((HERE / "interactive_pilot.py").read_text())
cell = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
            and any(isinstance(child, ast.ClassDef) and child.name == "PilotRuntime" for child in node.body))
namespace = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=cell.body[:-1], type_ignores=[])),
             "extracted_notebook_helpers", "exec"), namespace)
Runtime = namespace["PilotRuntime"]


class InteractiveTests(unittest.TestCase):
    def receipt(self, **changes):
        value = json.loads((HERE / "ADMISSION_TEMPLATE.json").read_text())
        value.update(read_only_provider_observation=True, identity_verified=True,
                     free_molab_gpu_verified=True, original_outputs_assessed=True,
                     original_results_usable=False, failure_cause_understood=True,
                     fallback_reason="original_failed", provider_status="ERROR",
                     observed_at_utc=datetime.now(timezone.utc).isoformat(),
                     provider_receipt_sha256="0" * 64)
        value.update(changes)
        raw = json.dumps(value).encode()
        return raw, Runtime.sha(raw)

    def test_frozen_public_payload_only(self):
        sources = Runtime.sources()
        self.assertEqual(set(sources), {"run_baseline.py", "pilot_dev.jsonl", "model_pins.json"})
        for name, digest in Runtime.SOURCE_HASHES.items():
            self.assertEqual(Runtime.sha(sources[name]), digest)
            self.assertEqual(sources[name], (HERE.parent / name).read_bytes())
        self.assertEqual(len(sources["pilot_dev.jsonl"].splitlines()), 48)

    def test_template_never_admits(self):
        raw = (HERE / "ADMISSION_TEMPLATE.json").read_bytes()
        with self.assertRaises(ValueError):
            Runtime.validate_admission(raw, Runtime.sha(raw))

    def test_terminal_identity_and_cause_guards(self):
        valid, digest = self.receipt()
        self.assertEqual(Runtime.validate_admission(valid, digest)["provider_status"], "ERROR")
        for change in ({"provider_status": "QUEUED"}, {"provider_status": "RUNNING"},
                       {"kernel_id": 150011759}, {"version": 2}, {"free_molab_gpu_verified": False},
                       {"paid_compute_allowed": True}, {"original_results_usable": True},
                       {"original_outputs_assessed": False}, {"failure_cause_understood": False},
                       {"provider_status": "COMPLETE"}, {"token": "not allowed"}):
            raw, digest = self.receipt(**change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                Runtime.validate_admission(raw, digest)
        raw, digest = self.receipt(provider_status="COMPLETE", fallback_reason="original_unusable")
        self.assertEqual(Runtime.validate_admission(raw, digest)["provider_status"], "COMPLETE")

    def test_receipt_hash_and_freshness(self):
        raw, digest = self.receipt()
        with self.assertRaises(ValueError):
            Runtime.validate_admission(raw, "f" * 64)
        for offset in (-86402, 62):
            raw, digest = self.receipt(observed_at_utc=(datetime.now(timezone.utc) + timedelta(seconds=offset)).isoformat())
            with self.assertRaises(ValueError):
                Runtime.validate_admission(raw, digest)

    def test_missing_admission_stops_before_gpu_or_process(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(Runtime, "qualify_gpu", side_effect=AssertionError("probe must not run")):
            root = Path(directory) / "attempt"
            with self.assertRaises(ValueError):
                Runtime.execute(b"{}", Runtime.sha(b"{}"), root, lambda *_: None)
            self.assertFalse(root.exists())

    def test_duplicate_attempt_and_fixed_command(self):
        raw, digest = self.receipt()
        with tempfile.TemporaryDirectory() as directory, patch.object(Runtime, "qualify_gpu", return_value={"qualified": True}):
            with self.assertRaises(FileExistsError):
                Runtime.execute(raw, digest, Path(directory), lambda *_: None)
        command = Runtime.model_command(Path("/s"), Path("/o"), Runtime.MODELS[0][1], Runtime.MODELS[0][2])
        expected = {"--device": "cuda:0", "--dtype": "float16", "--quantization": "bnb4",
                    "--max-examples": "48", "--max-wall-seconds": "650", "--max-new-tokens": "8"}
        for flag, value in expected.items():
            self.assertEqual(command[command.index(flag) + 1], value)
        self.assertNotIn("--allow-cpu", command)

    def test_scoped_archive_hashes_and_exclusions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "execution.json").write_text('{"status":"INCOMPLETE"}')
            (root / "secret.json").write_text("excluded")
            (root / "model.safetensors").write_bytes(b"excluded")
            (root / "hardware.json").symlink_to(root / "secret.json")
            archive = Runtime.envelope(root)
            with zipfile.ZipFile(archive) as z:
                self.assertEqual(set(z.namelist()), {"execution.json", "OUTPUT_MANIFEST.json"})
                manifest = json.loads(z.read("OUTPUT_MANIFEST.json"))
                for entry in manifest["files"]:
                    self.assertEqual(Runtime.sha(z.read(entry["path"])), entry["sha256"])

    def test_timeout_cleans_detached_descendant_and_keeps_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            child_code = "import time; time.sleep(30)"
            code = ("import subprocess,sys,time; from pathlib import Path; "
                    "p=subprocess.Popen([sys.executable,'-c'," + repr(child_code) + "],start_new_session=True); "
                    "Path(" + repr(str(root / "child.pid")) + ").write_text(str(p.pid)); time.sleep(30)")
            result = Runtime.foreground([sys.executable, "-c", code], dict(os.environ), root / "worker.log",
                                        1, time.monotonic() + 120, lambda: (root / "checkpoint").write_text("saved"))
            self.assertTrue(result["timed_out"])
            self.assertTrue(result["cleanup_complete"])
            self.assertTrue((root / "checkpoint").is_file())
            pid = int((root / "child.pid").read_text())
            state = Runtime.proc_identity(pid)
            self.assertTrue(state is None or state["state"] in {"Z", "X"})


if __name__ == "__main__":
    unittest.main()
