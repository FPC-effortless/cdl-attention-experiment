"""Offline guards for the cost-bearing launch path; no Kaggle imports or requests."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import build
import submit_once


class FakeApi:
    def __init__(self, fail=False, ref_prefix=""):
        self.calls = 0
        self.fail = fail
        self.ref_prefix = ref_prefix

    def kernels_status(self, ref):
        error = Exception("synthetic missing kernel")
        error.response = SimpleNamespace(status_code=404)
        raise error

    def kernels_list_with_response(self, **kwargs):
        return SimpleNamespace(kernels=[], next_page_token="")

    def kernels_push(self, folder, timeout, acc, no_run):
        self.calls += 1
        metadata = json.loads((Path(folder) / "kernel-metadata.json").read_text())
        if self.fail:
            raise TimeoutError("synthetic uncertain response")
        return SimpleNamespace(ref=self.ref_prefix + metadata["id"], url="https://www.kaggle.com/code/" + metadata["id"],
                               kernel_id=123, version_number=1, error="")


class LaunchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / "source"
        self.root.mkdir()
        for name in build.DEFAULT_FILES:
            file = self.root / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text("# inert fixture source\n")
        self.bundle = Path(self.temp.name) / "bundle"
        self.receipt = build.build(self.root, self.bundle, "example/cog021-fixture")
        self.attempts = Path(self.temp.name) / "attempts"
        self.snapshot = {"inventory_pagination_complete": True, "inventory_identity_complete": True,
                         "owned_kernels": [], "gpu_quota": {"pay_to_scale_enabled": False,
                         "remaining_seconds": 20000, "reserved_seconds": 0},
                         "observed_at_utc": "2026-12-04T00:00:00+00:00",
                         "active_latest_versions": [], "unknown_latest_versions": [],
                         "redacted_inventory_rows": [], "slot_count_scope": "fixture"}

    def tearDown(self):
        self.temp.cleanup()

    def test_local_verify_needs_no_provider(self):
        with patch.object(submit_once, "connect", side_effect=AssertionError("No auth")):
            checked = submit_once.verify(self.bundle, self.root)
        self.assertEqual(checked["run_sha256"], self.receipt["run_sha256"])

    def test_source_change_refuses_before_provider(self):
        (self.root / "train.py").write_text("# changed\n")
        api = FakeApi()
        with self.assertRaises(ValueError):
            submit_once.submit(self.bundle, self.root, self.receipt["run_sha256"], api, self.attempts)
        self.assertEqual(api.calls, 0)

    def test_quota_paid_existing_unknown_and_slots_refuse(self):
        cases = []
        paid = copy.deepcopy(self.snapshot); paid["gpu_quota"]["pay_to_scale_enabled"] = True; cases.append(paid)
        small = copy.deepcopy(self.snapshot); small["gpu_quota"]["remaining_seconds"] = 10799; cases.append(small)
        nan = copy.deepcopy(self.snapshot); nan["gpu_quota"]["remaining_seconds"] = float("nan"); cases.append(nan)
        old = copy.deepcopy(self.snapshot); old["owned_kernels"] = [{"ref": self.receipt["kernel_ref"]}]; cases.append(old)
        unknown = copy.deepcopy(self.snapshot); unknown["owned_kernels"] = [{"ref": "example/x", "enable_gpu": True, "status": "UNKNOWN"}]; cases.append(unknown)
        occupied = copy.deepcopy(self.snapshot); occupied["owned_kernels"] = [
            {"ref": "example/a", "enable_gpu": True, "status": "RUNNING"},
            {"ref": "example/b", "enable_gpu": True, "status": "QUEUED"}]; cases.append(occupied)
        for snapshot in cases:
            with self.subTest(snapshot=snapshot), self.assertRaises(ValueError):
                submit_once.preflight(snapshot, self.receipt)

    def test_exactly_once_with_attempt_before_request(self):
        api = FakeApi()
        original = api.kernels_push
        def push(*args, **kwargs):
            self.assertTrue((self.bundle / "SUBMISSION_ATTEMPT.json").exists())
            self.assertEqual(len(list(self.attempts.glob("*.json"))), 1)
            return original(*args, **kwargs)
        api.kernels_push = push
        with patch.object(submit_once, "inspect", return_value=self.snapshot):
            result = submit_once.submit(self.bundle, self.root, self.receipt["run_sha256"], api, self.attempts)
            self.assertTrue(result["accepted"])
            with self.assertRaises(FileExistsError):
                submit_once.submit(self.bundle, self.root, self.receipt["run_sha256"], api, self.attempts)
        self.assertEqual(api.calls, 1)

    def test_uncertain_request_never_retried(self):
        api = FakeApi(fail=True)
        with patch.object(submit_once, "inspect", return_value=self.snapshot):
            with self.assertRaises(RuntimeError):
                submit_once.submit(self.bundle, self.root, self.receipt["run_sha256"], api, self.attempts)
            self.assertTrue((self.bundle / "UNCERTAIN_SUBMISSION.json").exists())
            with self.assertRaises(FileExistsError):
                submit_once.submit(self.bundle, self.root, self.receipt["run_sha256"], api, self.attempts)
        self.assertEqual(api.calls, 1)

    def test_code_path_response_confirms_the_same_single_job(self):
        api = FakeApi(ref_prefix="/code/")
        with patch.object(submit_once, "inspect", return_value=self.snapshot):
            result = submit_once.submit(self.bundle, self.root, self.receipt["run_sha256"], api, self.attempts)
            self.assertTrue(result["accepted"])
            self.assertEqual(result["canonical_ref"], self.receipt["kernel_ref"])
            self.assertEqual(result["ref"], "/code/" + self.receipt["kernel_ref"])
            with self.assertRaises(FileExistsError):
                submit_once.submit(self.bundle, self.root, self.receipt["run_sha256"], api, self.attempts)
        self.assertEqual(api.calls, 1)

    def test_unexpected_response_path_is_preserved_and_not_retried(self):
        api = FakeApi(ref_prefix="/unexpected/")
        with patch.object(submit_once, "inspect", return_value=self.snapshot):
            with self.assertRaises(submit_once.SubmissionUncertain):
                submit_once.submit(self.bundle, self.root, self.receipt["run_sha256"], api, self.attempts)
            result = json.loads((self.bundle / "LAUNCH_RECEIPT.json").read_text())
            self.assertFalse(result["accepted"])
            self.assertEqual(result["ref"], "/unexpected/" + self.receipt["kernel_ref"])
            with self.assertRaises(FileExistsError):
                submit_once.submit(self.bundle, self.root, self.receipt["run_sha256"], api, self.attempts)
        self.assertEqual(api.calls, 1)

    def test_missing_saved_status_with_zero_reservation_is_not_claimed_running(self):
        snapshot = copy.deepcopy(self.snapshot)
        snapshot["inventory_identity_complete"] = False
        snapshot["owned_kernels"] = [{"ref": "example/draft", "enable_gpu": None,
                                      "status": "NOT_FOUND", "http_status": 404}]
        submit_once.preflight(snapshot, self.receipt)
        snapshot["gpu_quota"]["reserved_seconds"] = 1
        with self.assertRaises(ValueError):
            submit_once.preflight(snapshot, self.receipt)

    def test_calibration_requires_real_shape_coverage_and_budget(self):
        path = Path(__file__).with_name("run_template.py")
        spec = importlib.util.spec_from_file_location("worker_fixture", path)
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        module.JOB = {"study": build.STUDY, "matrix_shards": build.matrix_shards(), "source_manifest": {"files": {"train.py": "fixture"}}}
        expected_jobs = module.JOB["matrix_shards"][0]
        record = {"status": "passed", "device": "cuda:0", "planned_fit_count": 18,
                  "training_steps": 2700, "estimated_training_seconds": 486,
                  "estimated_evaluation_replay_profile_checkpoint_seconds": 36,
                  "conservative_required_seconds": 978.6,
                  "shard_index": 0, "shard_count": 2, "planned_jobs": expected_jobs,
                  "source": {"train.py": "fixture"}, "engineering_only": True, "scientific_fit_count": 0,
                  "families": {name: {"seconds_per_update": 0.01, "history_batch_size": 32,
                                      "peak_allocated_bytes": 100, "warmup_updates": 8,
                                      "timed_updates": 24, "streaming_parity": True,
                                      "cpu_cuda_forward_max_abs_error": 0.0,
                                      "cpu_cuda_gradient_max_abs_error": 0.0,
                                      "measured_evaluation_replay_profile_checkpoint_seconds": 2.0}
                               for name in build.STUDY["families"]}}
        self.assertAlmostEqual(module.verify_calibration(record, 0, 1000), 978.6)
        for field, value in (("device", "cpu"), ("planned_fit_count", 1),
                             ("conservative_required_seconds", 1500), ("status", "blocked"),
                             ("estimated_evaluation_replay_profile_checkpoint_seconds", 0.0),
                             ("source", {}), ("planned_jobs", [])):
            wrong = copy.deepcopy(record); wrong[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                module.verify_calibration(wrong, 0, 1000)
        for field, value in (("streaming_parity", False), ("warmup_updates", 7),
                             ("timed_updates", 23), ("cpu_cuda_gradient_max_abs_error", float("nan")),
                             ("measured_evaluation_replay_profile_checkpoint_seconds", -1.0)):
            wrong = copy.deepcopy(record); wrong["families"]["cog"][field] = value
            with self.subTest(family_field=field), self.assertRaises(ValueError):
                module.verify_calibration(wrong, 0, 1000)


if __name__ == "__main__":
    unittest.main()
