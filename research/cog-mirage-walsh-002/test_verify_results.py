"""Verifier contract tests with temporary fabricated metadata, never fit evidence."""

import copy
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np
import torch

import verify_results as verify


def write_json(path, value):
    path.write_text(verify.canonical(value) + "\n")


def checkpoint_bytes(value):
    buffer = io.BytesIO()
    torch.save(value, buffer)
    return buffer.getvalue()


def make_receipt(path, arm="walsh", seed=17, step=64, numpy_version="2.2.6"):
    """Manufactured schema/integrity fixture, not a representation of training."""
    path.mkdir()
    config = {"arm": arm, "seed": seed, "total_steps": 3072, "batch": 32, "seq": 1024,
              "lr": .0003, "threads": 2, "eval_every": 256, "device": "cuda", "precision": "fp32",
              "band": 17, "weight_decay": .1, "betas": [.9, .95]}
    identity = {"schema": "cog-walsh002-training-v1", "config": config,
                "dataset": copy.deepcopy(verify.EXPECTED_DATA), "sources": verify.load_source_pins(),
                "torch_version": "2.11.0+cu130", "numpy_version": numpy_version}
    identity_sha = verify.digest(verify.canonical(identity).encode())
    metadata = {**copy.deepcopy(verify.EXPECTED_DATA), "schema": "cog-walsh002-data-v1", "test_accessed": False}
    plan = np.random.default_rng(seed + 100_000).integers(
        0, verify.EXPECTED_SPLITS["train"]["bytes"] - 1024, (3072, 32), dtype=np.int64)
    np.save(path / "sampler_starts.npy", plan, allow_pickle=False)
    plan_sha = verify.digest(plan.astype("<i8").tobytes())
    prefix_sha = verify.digest(plan[:step].astype("<i8").tobytes())
    run = {"identity": identity, "identity_sha256": identity_sha, "dataset_manifest": metadata,
           "sample_plan_sha256": plan_sha, "full_horizon_targets": verify.TARGETS,
           "hardware": "explicit synthetic metadata fixture", "test_accessed": False}
    write_json(path / "run.json", run)
    targets = verify.EXPECTED_SPLITS["validation"]["bytes"] - 1
    initial = {"bpb": 4.0, "targets": targets, "total_nll": 4.0 * targets * math.log(2)}
    final = {"bpb": 3.0, "targets": targets, "total_nll": 3.0 * targets * math.log(2)}
    best_step = step if step % 256 == 0 else 0
    best_bpb = final["bpb"] if best_step else initial["bpb"]
    history = "\n".join(verify.canonical({"event": "validation", "step": n, "validation": score})
                         for n, score in ((0, initial), (step, final))).encode() + b"\n"
    (path / "metrics.jsonl").write_bytes(history)
    model = {"explicit_fixture_tensor": torch.tensor([.25])}
    latest = {"schema": "cog-walsh002-checkpoint-v1", "identity_sha256": identity_sha,
              "step": step, "model": model, "optimizer": {"state": {}, "param_groups": []},
              "torch_rng": torch.get_rng_state(), "sample_plan_sha256": plan_sha, "sample_sha256": prefix_sha,
              "initial_validation": initial, "current_validation": final,
              "best_step": best_step, "best_validation": best_bpb, "best_model": model,
              "metrics_bytes": len(history), "metrics_sha256": verify.digest(history)}
    best = {"identity_sha256": identity_sha, "step": best_step, "model": model, "validation_bpb": best_bpb}
    latest_raw, best_raw = checkpoint_bytes(latest), checkpoint_bytes(best)
    (path / "latest.pt").write_bytes(latest_raw)
    (path / "best.pt").write_bytes(best_raw)
    write_json(path / "progress.json", {"step": step, "latest_sha256": verify.digest(latest_raw), "checkpoint_seconds": .1})
    result = {"schema": "cog-walsh002-result-v1", "identity_sha256": identity_sha,
              "arm": arm, "seed": seed, "status": "complete" if step == 3072 else "paused",
              "evidence_kind": "real_text", "test_accessed": False,
              "step": step, "targets": step * 32 * 1024, "full_horizon_targets": verify.TARGETS,
              "initial_validation": initial, "final_validation": final, "validation_bpb": 3.0,
              "best_step": best_step, "best_validation_bpb": best_bpb,
              "sample_plan_sha256": plan_sha, "sample_sha256": prefix_sha,
              "latest_checkpoint_sha256": verify.digest(latest_raw), "best_checkpoint_sha256": verify.digest(best_raw)}
    write_json(path / "final.json", result)
    return path


def mutate_identity(path, mutate):
    run = json.loads((path / "run.json").read_text())
    mutate(run["identity"])
    run["identity_sha256"] = verify.digest(verify.canonical(run["identity"]).encode())
    write_json(path / "run.json", run)


class VerifyResultsTests(unittest.TestCase):
    def test_prefix_directory_and_zip_are_descriptive_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            receipt = make_receipt(root / "receipt")
            summary = verify.verify_panel(receipt)
            self.assertTrue(summary["valid_receipt_panel"])
            self.assertTrue(summary["prefix_descriptive_only"])
            self.assertFalse(summary["full_horizon_panel"])
            self.assertFalse(summary["architecture_promotion_approved"])
            self.assertFalse(summary["language_noninferiority_vs_native"]["passed"])
            self.assertTrue(all(not gate["benefit_supported"] for gate in summary["exploratory_incremental_benefits"]))
            archive = root / "receipt.zip"
            with zipfile.ZipFile(archive, "w") as handle:
                for name in verify.FILES:
                    handle.write(receipt / name, name)
            other = verify.verify_panel(archive)
            self.assertEqual(summary["analysis"], other["analysis"])

    def test_wrong_status_or_step_is_rejected(self):
        for field, value in (("status", "complete"), ("step", 65)):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                receipt = make_receipt(Path(directory) / "receipt")
                result = json.loads((receipt / "final.json").read_text())
                result[field] = value
                write_json(receipt / "final.json", result)
                with self.assertRaisesRegex(ValueError, "status/step|targets/step"):
                    verify.validate_receipt(receipt)

    def test_wrong_corpus_is_rejected_even_with_rehashed_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            receipt = make_receipt(Path(directory) / "receipt")
            mutate_identity(receipt, lambda identity: identity["dataset"]["splits"]["train"].update(sha256="0" * 64))
            with self.assertRaisesRegex(ValueError, "Pinned corpus"):
                verify.validate_receipt(receipt)

    def test_wrong_source_is_rejected_even_with_rehashed_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            receipt = make_receipt(Path(directory) / "receipt")
            mutate_identity(receipt, lambda identity: identity["sources"].update({verify.TRAINER_SOURCE_PATHS[0]: "0" * 64}))
            with self.assertRaisesRegex(ValueError, "Pinned training source"):
                verify.validate_receipt(receipt)

    def test_unregistered_arm_or_seed_is_rejected(self):
        for field, value, error in (("arm", "unregistered", "Unexpected arm"), ("seed", 999, "Unexpected seed")):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                receipt = make_receipt(Path(directory) / "receipt")
                mutate_identity(receipt, lambda identity: identity["config"].update({field: value}))
                with self.assertRaisesRegex(ValueError, error):
                    verify.validate_receipt(receipt)

    def test_shortened_training_horizon_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            receipt = make_receipt(Path(directory) / "receipt")
            mutate_identity(receipt, lambda identity: identity["config"].update(total_steps=64))
            with self.assertRaisesRegex(ValueError, "full-horizon protocol"):
                verify.validate_receipt(receipt)

    def test_actual_sample_plan_and_checkpoint_bytes_are_verified(self):
        for artifact in ("sampler_starts.npy", "latest.pt"):
            with self.subTest(artifact=artifact), tempfile.TemporaryDirectory() as directory:
                receipt = make_receipt(Path(directory) / "receipt")
                if artifact.endswith(".npy"):
                    plan = np.load(receipt / artifact)
                    plan[0, 0] += 1
                    np.save(receipt / artifact, plan, allow_pickle=False)
                    pattern = "Actual sample plan"
                else:
                    with (receipt / artifact).open("ab") as handle:
                        handle.write(b"changed")
                    pattern = "checkpoint file SHA-256"
                with self.assertRaisesRegex(ValueError, pattern):
                    verify.validate_receipt(receipt)

    def test_mixed_environment_and_duplicate_fit_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            one = make_receipt(root / "one")
            other = make_receipt(root / "other", arm="band", numpy_version="different")
            with self.assertRaisesRegex(ValueError, "Mixed framework"):
                verify.verify_panel([one, other])
            with self.assertRaisesRegex(ValueError, "Duplicate arm/seed"):
                verify.verify_panel([one, one])


if __name__ == "__main__":
    unittest.main(verbosity=2)
