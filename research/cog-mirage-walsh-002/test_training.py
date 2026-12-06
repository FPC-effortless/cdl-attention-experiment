"""Recovery and data-isolation tests; these fixtures are not research results."""

from contextlib import redirect_stdout
from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
import torch

import data
import train

RECOVERY_RESULTS = []


def fixture():
    generator = np.random.default_rng(64021)
    arrays = {"train": generator.integers(0, 256, 1007, dtype=np.uint8),
              "validation": generator.integers(0, 256, 102, dtype=np.uint8)}
    metadata = {
        "dataset": "explicit-engineering-fixture", "config": "recovery-only",
        "revision": "fixture-v1", "encoding": "generated uint8 test values",
        "evidence_kind": "engineering_fixture", "test_accessed": False,
        "splits": {name: {"bytes": len(array), "sha256": hashlib.sha256(array.tobytes()).hexdigest()}
                   for name, array in arrays.items()},
    }
    return arrays, metadata


def quiet_run(*args, **kwargs):
    with redirect_stdout(io.StringIO()):
        return train.run(*args, **kwargs)


def equal_nested(case, left, right):
    if torch.is_tensor(left):
        case.assertTrue(torch.equal(left, right), "Restored tensor differs")
    elif isinstance(left, dict):
        case.assertEqual(left.keys(), right.keys())
        for key in left:
            equal_nested(case, left[key], right[key])
    elif isinstance(left, (tuple, list)):
        case.assertEqual(len(left), len(right))
        for a, b in zip(left, right):
            equal_nested(case, a, b)
    else:
        case.assertEqual(left, right)


class TrainingRecoveryTests(unittest.TestCase):
    def test_interrupted_matches_uninterrupted(self):
        arrays, metadata = fixture()
        prefix_hashes, full_hashes = set(), set()
        for arm in ("native", "walsh", "combined_geo"):
            with self.subTest(arm=arm), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                config = train.Config(arm=arm, seed=73, total_steps=4, batch=2, seq=35,
                                      threads=1, eval_every=2, device="cpu")
                callbacks = []
                def callback(payload):
                    self.assertTrue(all(Path(path).is_file() for path in payload["files"]))
                    callbacks.append(payload["step"])
                full = quiet_run(config, arrays, metadata, root / "full")
                partial = quiet_run(config, arrays, metadata, root / "resumed", stop_after=2,
                                    checkpoint_callback=callback)
                self.assertEqual(partial["status"], "paused")
                resumed = quiet_run(config, arrays, metadata, root / "resumed", stop_after=4,
                                    checkpoint_callback=callback)
                a = torch.load(root / "full" / "latest.pt", map_location="cpu", weights_only=False)
                b = torch.load(root / "resumed" / "latest.pt", map_location="cpu", weights_only=False)
                for key in ("model", "optimizer", "torch_rng", "best_model", "best_step", "best_validation"):
                    equal_nested(self, a[key], b[key])
                self.assertEqual(full["sample_sha256"], resumed["sample_sha256"])
                self.assertEqual(full["final_validation"], resumed["final_validation"])
                self.assertEqual(resumed["final_validation"]["targets"], len(arrays["validation"]) - 1)
                self.assertEqual(resumed["targets"], 4 * 2 * 35)
                self.assertEqual(resumed["status"], "complete")
                self.assertIn(0, callbacks)
                self.assertIn(2, callbacks)
                self.assertIn(4, callbacks)
                prefix_hashes.add(partial["sample_sha256"])
                full_hashes.add(full["sample_sha256"])
                RECOVERY_RESULTS.append({
                    "arm": arm, "steps": 4, "interrupted_at": 2,
                    "parameters_exact": True, "optimizer_exact": True,
                    "rng_exact": True, "validation_exact": True,
                    "sample_sha256": full["sample_sha256"],
                })
        self.assertEqual(len(prefix_hashes), 1)
        self.assertEqual(len(full_hashes), 1)

    def test_resume_rejects_changed_sources_and_config(self):
        arrays, metadata = fixture()
        config = train.Config(arm="walsh", total_steps=4, batch=2, seq=17, eval_every=2, device="cpu", threads=1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run"
            quiet_run(config, arrays, metadata, path, stop_after=2)
            altered = train._source_manifest()
            altered[next(iter(altered))] = "0" * 64
            with patch.object(train, "_source_manifest", return_value=altered):
                with self.assertRaisesRegex(ValueError, "Resume blocked"):
                    quiet_run(config, arrays, metadata, path, stop_after=4)
            with self.assertRaisesRegex(ValueError, "Resume blocked"):
                quiet_run(replace(config, total_steps=5), arrays, metadata, path, stop_after=4)
            wrong_meta = json.loads(json.dumps(metadata))
            wrong_meta["revision"] = "fixture-v2"
            with self.assertRaisesRegex(ValueError, "Resume blocked"):
                quiet_run(config, arrays, wrong_meta, path, stop_after=4)

    def test_unscheduled_pause_does_not_change_best_selection(self):
        arrays, metadata = fixture()
        config = train.Config(arm="walsh", total_steps=4, batch=2, seq=17, eval_every=2, device="cpu", threads=1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            full = quiet_run(config, arrays, metadata, root / "full")
            quiet_run(config, arrays, metadata, root / "resumed", stop_after=1)
            resumed = quiet_run(config, arrays, metadata, root / "resumed")
            a = torch.load(root / "full" / "latest.pt", weights_only=True)
            b = torch.load(root / "resumed" / "latest.pt", weights_only=True)
            for key in ("model", "optimizer", "best_model", "best_step", "best_validation"):
                equal_nested(self, a[key], b[key])
            self.assertEqual(full["final_validation"], resumed["final_validation"])
            events = [json.loads(line) for line in (root / "resumed" / "metrics.jsonl").read_text().splitlines()]
            paused_eval = [event for event in events if event["event"] == "validation" and event["step"] == 1]
            self.assertEqual(len(paused_eval), 1)
            self.assertFalse(paused_eval[0]["checkpoint_selection_eligible"])

    def test_metrics_history_cannot_be_silently_rewritten(self):
        arrays, metadata = fixture()
        config = train.Config(arm="walsh", total_steps=2, batch=2, seq=17, eval_every=1, device="cpu", threads=1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run"
            quiet_run(config, arrays, metadata, path, stop_after=1)
            metrics = path / "metrics.jsonl"
            original = metrics.read_bytes()
            metrics.write_bytes(b"!" + original[1:])
            with self.assertRaisesRegex(ValueError, "history SHA-256 mismatch"):
                quiet_run(config, arrays, metadata, path, stop_after=2)

    def test_test_split_and_forged_bytes_rejected(self):
        arrays, metadata = fixture()
        with self.assertRaisesRegex(ValueError, "TEST is forbidden"):
            train._data_identity({**arrays, "test": arrays["validation"]}, metadata)
        forged = dict(arrays)
        forged["train"] = arrays["train"].copy()
        forged["train"][0] ^= 1
        with self.assertRaisesRegex(ValueError, "manifest mismatch"):
            train._data_identity(forged, metadata)

    def test_output_collision_rejected(self):
        arrays, metadata = fixture()
        config = train.Config(arm="walsh", total_steps=1, batch=2, seq=17, device="cpu", threads=1)
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "without this experiment"):
                quiet_run(config, arrays, metadata, directory)

    def test_cuda_has_no_cpu_fallback(self):
        arrays, metadata = fixture()
        with patch.object(torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "no CPU fallback"):
                quiet_run(train.Config(arm="walsh"), arrays, metadata, "unused-test-output")


class DataIsolationTests(unittest.TestCase):
    def test_only_train_and_validation_downloaded_and_cache_verified(self):
        revision = "a" * 40
        files = [f"{data.DATASET_CONFIG}/{split}-00000-of-00001.parquet" for split in ("train", "validation", "test")]
        accessed = []
        def downloader(pinned, split, shards, destination):
            self.assertEqual(pinned, revision)
            self.assertNotEqual(split, "test")
            accessed.append(split)
            raw = (split + " fixture row\n").encode()
            destination.write_bytes(raw)
            return {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(), "rows": 1, "shards": shards}
        with tempfile.TemporaryDirectory() as directory:
            with patch("huggingface_hub.list_repo_files", return_value=files), patch.object(data, "_download_split", side_effect=downloader):
                arrays, metadata = data.prepare_data(revision, directory)
            self.assertEqual(accessed, ["train", "validation"])
            self.assertEqual(set(arrays), {"train", "validation"})
            self.assertFalse(metadata["test_accessed"])
            with patch("huggingface_hub.list_repo_files", side_effect=AssertionError("Unexpected network reload")):
                again, _ = data.prepare_data(revision, directory)
                self.assertTrue(np.array_equal(arrays["train"], again["train"]))
            path = Path(directory) / f"wikitext-103-raw-v1-{revision}" / "train.bin"
            raw = path.read_bytes()
            path.write_bytes(b"!" + raw[1:])
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                data.prepare_data(revision, directory)

    def test_unpinned_revision_rejected(self):
        for revision in ("", "main", "a" * 39, "g" * 40):
            with self.subTest(revision=revision), self.assertRaisesRegex(ValueError, "commit SHA"):
                data.prepare_data(revision, "unused-test-cache")


if __name__ == "__main__":
    started = time.perf_counter()
    suite = unittest.defaultTestLoader.loadTestsFromModule(__import__(__name__))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    evidence = {
        "evidence_kind": "engineering_fixture", "scientific_training_results": False,
        "torch_version": str(torch.__version__), "tests_run": result.testsRun,
        "failures": len(result.failures), "errors": len(result.errors),
        "passed": result.wasSuccessful(), "elapsed_seconds": time.perf_counter() - started,
        "recovery_runs": RECOVERY_RESULTS,
    }
    destination = Path(__file__).resolve().parent / "evidence" / "training_recovery.json"
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(evidence, indent=2) + "\n")
    raise SystemExit(0 if result.wasSuccessful() else 1)
