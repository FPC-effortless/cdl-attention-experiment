"""Fabricated receipt fixtures test analysis mechanics, never model quality."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from analyze_equal_compute import ARMS, SEEDS, BUDGETS, summarize, observed_time_to_quality


def fake_panel():
    records, plans = [], {}
    for seed in SEEDS:
        for index, arm in enumerate(ARMS):
            steps = (10 + index, 20 + 2 * index, 40 + 4 * index)
            rng = np.random.default_rng(seed + 100000)
            starts = rng.integers(0, 5000 - 1024, size=(steps[-1], 32), dtype=np.int64)
            plan = {"arm": arm, "seed": seed, "status": "complete", "evidence_kind": "real_text",
                    "test_accessed": False, "config": {"total_seconds": 60.0, "batch": 32, "seq": 1024, "precision": "fp32"},
                    "initial_validation": {"bpb": 4.0, "targets": 5},
                    "sampler": {"seed": seed + 100000, "train_length": 5000,
                                "algorithm": "numpy.default_rng.PCG64 integers", "sample_file": "consumed_starts.npy"},
                    "dataset": {"splits": {"train": {"bytes": 5000, "sha256": "engineering-only-train"},
                                           "validation": {"bytes": 6, "sha256": "engineering-only-validation"}}, "test_accessed": False},
                    "observations": []}
            for budget, step, bpb in zip(BUDGETS, steps, (3.5, 3.1, 2.7)):
                plan["observations"].append({"budget_seconds": budget, "training_seconds": budget + .03,
                    "step": step, "targets": step * 32 * 1024,
                    "validation": {"bpb": bpb + .01 * index + .001 * seed, "targets": 5},
                    "overshoot_seconds": .03, "last_update_seconds": .08,
                    "sample_sha256": hashlib.sha256(starts[:step].astype("<i8").tobytes()).hexdigest()})
            records.append(plan)
            plans[(arm, seed)] = starts
    return records, plans


class EqualComputeAnalysisTests(unittest.TestCase):
    def test_complete_panel_different_exposure_and_common_prefixes(self):
        records, plans = fake_panel()
        result = summarize(records, sample_plans=plans)
        self.assertEqual(result["fit_count"], 15)
        self.assertEqual(len(result["by_budget"]), 15)
        self.assertEqual(len(result["paired_contrasts"]), 18)
        self.assertEqual(len(result["time_to_quality"]), 30)
        self.assertEqual(len(result["paired_sampler_checks"]["common_prefixes"]), 9)
        self.assertFalse(result["architecture_promotion"])
        contrast = result["paired_contrasts"][0]
        self.assertAlmostEqual(contrast["absolute_bpb_difference"]["mean"], .01)
        # Different final update counts are permitted and actually present.
        self.assertNotEqual(records[0]["observations"][-1]["sample_sha256"], records[1]["observations"][-1]["sample_sha256"])

    def test_regenerated_and_saved_array_evidence_agree(self):
        records, plans = fake_panel()
        regenerated = summarize(records)
        with tempfile.TemporaryDirectory() as temp:
            key = ("native", 17)
            path = Path(temp) / "consumed_starts.npy"
            np.save(path, plans[key], allow_pickle=False)
            saved = summarize(records, sample_plans={key: path})
        self.assertEqual(regenerated["paired_contrasts"], saved["paired_contrasts"])
        self.assertEqual(regenerated["paired_sampler_checks"]["common_prefixes"], saved["paired_sampler_checks"]["common_prefixes"])

    def test_missing_seed_duplicate_and_partial_rejected(self):
        records, _ = fake_panel()
        with self.assertRaisesRegex(ValueError, "all 15"):
            summarize(records[:-1])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            summarize(records + [records[0]])
        records[0]["status"] = "partial"
        with self.assertRaisesRegex(ValueError, "partial/failed"):
            summarize(records)

    def test_clock_budget_and_overshoot_mismatches_rejected(self):
        records, _ = fake_panel()
        wrong = copy.deepcopy(records)
        wrong[0]["config"]["total_seconds"] = 120
        with self.assertRaisesRegex(ValueError, "fixed clock budget"):
            summarize(wrong)
        wrong = copy.deepcopy(records)
        wrong[0]["observations"][0]["training_seconds"] = 15.5
        wrong[0]["observations"][0]["overshoot_seconds"] = .5
        with self.assertRaisesRegex(ValueError, "one crossing update"):
            summarize(wrong)
        wrong = copy.deepcopy(records)
        wrong[0]["observations"][0]["overshoot_seconds"] = .01
        with self.assertRaisesRegex(ValueError, "accounting mismatch"):
            summarize(wrong)
        wrong = copy.deepcopy(records)
        for row in wrong:
            row["config"]["lr"] = .001
        with self.assertRaisesRegex(ValueError, "learning-rate schedule"):
            summarize(wrong)

    def test_source_environment_and_identity_consistency(self):
        records, _ = fake_panel()
        for row in records:
            row["sources"] = {"equal_compute_sha256": "engineering-only-source"}
            row["environment"] = {"gpu": "engineering-only-device"}
            row["identity"] = {key: row[key] for key in ("config", "dataset", "sources", "environment")}
            row["identity"]["clock"] = "synchronized_perf_counter"
            row["identity_sha256"] = hashlib.sha256(json.dumps(row["identity"], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        self.assertTrue(summarize(records)["provenance_checks"]["identity_checked"])
        wrong = copy.deepcopy(records)
        wrong[0]["identity_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "identity SHA-256"):
            summarize(wrong)
        wrong = copy.deepcopy(records)
        wrong[0]["environment"] = {"gpu": "different-engineering-device"}
        wrong[0]["identity"]["environment"] = wrong[0]["environment"]
        wrong[0]["identity_sha256"] = hashlib.sha256(json.dumps(wrong[0]["identity"], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        with self.assertRaisesRegex(ValueError, "environment receipts differ"):
            summarize(wrong)

    def test_sampler_and_corpus_mismatches_rejected(self):
        records, plans = fake_panel()
        wrong = copy.deepcopy(records)
        wrong[0]["observations"][1]["sample_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "sample hash"):
            summarize(wrong)
        plans[("native", 17)] = plans[("native", 17)].copy()
        plans[("native", 17)][0, 0] += 1
        with self.assertRaisesRegex(ValueError, "Saved sample starts"):
            summarize(records, plans)
        wrong = copy.deepcopy(records)
        wrong[0]["dataset"]["splits"]["train"]["sha256"] = "different-engineering-corpus"
        with self.assertRaisesRegex(ValueError, "corpus manifests"):
            summarize(wrong)

    def test_threshold_brackets_censoring_and_later_regression(self):
        rows = [{"budget_seconds": t, "training_seconds": t + .03, "validation": {"bpb": b}}
                for t, b in zip(BUDGETS, (3.2, 2.7, 3.1))]
        got = observed_time_to_quality({"bpb": 4.0}, rows, 2.8)
        self.assertEqual(got["observation_bracket_seconds"], [15.03, 30.03])
        self.assertEqual(got["first_observed_seconds"], 30.03)
        self.assertFalse(got["qualifies_at_final_observation"])
        censored = observed_time_to_quality({"bpb": 4.0}, [{**r, "validation": {"bpb": 3.5}} for r in rows], 3.0)
        self.assertTrue(censored["right_censored"])
        self.assertIsNone(censored["first_observed_seconds"])
        self.assertEqual(censored["censor_at_seconds"], 60.03)
        initial = observed_time_to_quality({"bpb": 2.5}, rows, 2.8)
        self.assertEqual(initial["first_observed_seconds"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
