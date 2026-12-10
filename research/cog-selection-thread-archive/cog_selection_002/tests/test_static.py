"""Scientific boundary and regression checks for static shortlist replay."""
import copy
import importlib.util
import itertools
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from cogselect.static import (
    FEATURES, POLICIES, StaticProtocolError, adjudicate, analyze_static,
    decide_static, feature_view, mean_labels, own_target_reproduction,
    prepare_data, ridge_predictions, run_static,
)

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "sources/cog-surrogate-001/evidence/normalized.json"


class StaticReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(INPUT.read_text())
        cls.groups, cls.inventory = prepare_data(cls.data)

    def test_inventory_retains_complete_seed_groups(self):
        self.assertEqual(self.inventory["input_rows"], 51)
        self.assertEqual(self.inventory["primary_rows"], 36)
        self.assertEqual(len(self.groups), 12)
        self.assertEqual(self.inventory["excluded_or_reference_rows"], 15)
        self.assertTrue(all(g["seeds"] == [9501, 9511, 9529] for g in self.groups))

    def test_original_ridge_numerics_match_independent_source(self):
        spec = importlib.util.spec_from_file_location("historical_selector", ROOT / "sources/cog-surrogate-001/selector.py")
        original = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(original)
        for held in itertools.combinations(range(12), 3):
            train = [g for i, g in enumerate(self.groups) if i not in held]
            candidate = [self.groups[i] for i in held]
            train_x = np.asarray([[g["features"][f] for f in FEATURES] for g in train])
            held_x = np.asarray([[g["features"][f] for f in FEATURES] for g in candidate])
            y = mean_labels(train, "language_bpb")
            expected = original.predict(train_x, y, held_x)["ridge"]
            actual = ridge_predictions(feature_view(train), y, feature_view(candidate))
            np.testing.assert_array_equal(list(actual.values()), expected)

    def test_regret_reproduces_published_mean(self):
        result = own_target_reproduction(self.groups)
        loss = result["language_bpb"]["mean_regret"]
        self.assertAlmostEqual(loss["ridge_top1"], .004090796513521704, places=14)
        self.assertAlmostEqual(loss["random_top1"], .012174008409653781, places=14)
        self.assertGreater(1 - loss["ridge_top1"] / loss["random_top1"], .663)
        self.assertLess(1 - loss["ridge_top1"] / loss["random_top1"], .665)

    def test_protected_metric_rejected(self):
        d = copy.deepcopy(self.data)
        d["metric_specs"]["reset"]["protected"] = True
        with self.assertRaises(StaticProtocolError):
            prepare_data(d)

    def test_test_role_rejected(self):
        d = copy.deepcopy(self.data)
        d["metric_specs"]["language_bpb"]["role"] = "TEST"
        with self.assertRaises(StaticProtocolError):
            prepare_data(d)

    def test_test_access_flag_required_false(self):
        for flag in (True, None, "false"):
            d = copy.deepcopy(self.data)
            d["data_contract"]["official_test_accessed"] = flag
            with self.assertRaises(StaticProtocolError):
                prepare_data(d)

    def test_extra_labels_rejected(self):
        d = copy.deepcopy(self.data)
        d["rows"][0]["labels"]["test_loss"] = 1.0
        with self.assertRaises(StaticProtocolError):
            prepare_data(d)

    def test_incomplete_seed_group_rejected(self):
        d = copy.deepcopy(self.data)
        del d["rows"][0]
        with self.assertRaises(StaticProtocolError):
            prepare_data(d)

    def test_duplicate_seed_rejected(self):
        d = copy.deepcopy(self.data)
        d["rows"][1]["seed"] = d["rows"][0]["seed"]
        with self.assertRaises(StaticProtocolError):
            prepare_data(d)

    def test_held_outcomes_cannot_change_decisions(self):
        train, held = self.groups[3:], self.groups[:3]
        before = {p: decide_static(feature_view(train), mean_labels(train, "language_bpb"), feature_view(held), p)
                  for p in POLICIES}
        poisoned = copy.deepcopy(held)
        for i, g in enumerate(poisoned):
            for row in g["seed_labels"].values():
                row["language_bpb"] = 1000.0 - i * 100
                row["eight_long"] = 1.0
                row["reset"] = 0.0
        after = {p: decide_static(feature_view(train), mean_labels(train, "language_bpb"), feature_view(poisoned), p)
                 for p in POLICIES}
        self.assertEqual(before, after)

    def test_selector_rejects_label_bearing_candidate_view(self):
        train, held = self.groups[3:], self.groups[:3]
        view = feature_view(held)
        view[0]["labels"] = {"language_bpb": 1.0}
        with self.assertRaises(StaticProtocolError):
            decide_static(feature_view(train), mean_labels(train, "language_bpb"), view, "ridge_top1")

    def test_configuration_overlap_rejected(self):
        train, held = self.groups[:9], self.groups[8:]
        with self.assertRaises(StaticProtocolError):
            ridge_predictions(feature_view(train), mean_labels(train, "language_bpb"), feature_view(held))

    def test_random_top2_exact_inclusion_and_no_rng(self):
        train, held = self.groups[3:], self.groups[:3]
        decision = decide_static(feature_view(train), mean_labels(train, "language_bpb"), feature_view(held), "random_top2")
        self.assertEqual(len(decision["shortlists"]), 3)
        for g in held:
            p = sum(s["probability"] for s in decision["shortlists"] if g["config_id"] in s["ids"])
            self.assertAlmostEqual(p, 2 / 3)

    def test_diversity_protects_distinct_structure(self):
        held = [self.groups[0], self.groups[1], self.groups[4]]
        train = [g for g in self.groups if g not in held]
        decision = decide_static(feature_view(train), mean_labels(train, "language_bpb"), feature_view(held), "diverse_top2")
        lookup = {g["config_id"]: g["temporal_class"] for g in held}
        self.assertEqual(len({lookup[c] for c in decision["shortlists"][0]["ids"]}), 2)

    def test_constant_memory_targets_do_not_claim_success(self):
        result = own_target_reproduction(self.groups)
        for m in ("four_paired", "eight_paired", "revision"):
            self.assertEqual(result[m]["status"], "constant_target_no_discrimination")
            self.assertIsNone(result[m]["mean_regret"])
            self.assertFalse(result[m]["competence_inferred"])

    def test_language_finalist_vs_memory_coverage_kept_separate(self):
        held = copy.deepcopy(self.groups[:2])
        for i, g in enumerate(held):
            for labels in g["seed_labels"].values():
                labels.update(language_bpb=float(2 + i), eight_long=float(i), reset=float(i))
        decision = {"shortlists": [{"ids": [g["config_id"] for g in held], "probability": 1.0}]}
        scores = adjudicate(decision, held)
        self.assertEqual(scores["metrics"]["eight_long"]["best_available_regret"], 0.0)
        self.assertEqual(scores["metrics"]["eight_long"]["language_finalist_regret"], 1.0)

    def test_train_fold_standardization_excludes_extreme_held_features(self):
        train, held = self.groups[3:], copy.deepcopy(self.groups[:3])
        view = feature_view(held)
        first = ridge_predictions(feature_view(train), mean_labels(train, "language_bpb"), view)
        # Alter another held-out candidate. A transductive scaler would change
        # the first candidate prediction; a train-fold-only scaler cannot.
        view[1]["features"]["parameter_count"] *= 100000
        second = ridge_predictions(feature_view(train), mean_labels(train, "language_bpb"), view)
        self.assertEqual(first[view[0]["config_id"]], second[view[0]["config_id"]])

    def test_nested_seed_holdout_excludes_every_held_seed_label(self):
        train, held = self.groups[3:], self.groups[:3]
        training_seeds = [9501, 9529]
        before = decide_static(feature_view(train), mean_labels(train, "language_bpb", training_seeds),
                               feature_view(held), "ridge_top2")
        poison_train, poison_held = copy.deepcopy(train), copy.deepcopy(held)
        for i, g in enumerate(poison_train + poison_held):
            g["seed_labels"][9511]["language_bpb"] = 1000.0 + i * 100
        after = decide_static(feature_view(poison_train), mean_labels(poison_train, "language_bpb", training_seeds),
                              feature_view(poison_held), "ridge_top2")
        self.assertEqual(before, after)

    def test_random_probability_mass_checked(self):
        with self.assertRaises(StaticProtocolError):
            adjudicate({"shortlists": [{"ids": [self.groups[0]["config_id"]], "probability": .5}]},
                       self.groups[:3])

    def test_ridge_language_shortlist_memory_regret_is_not_own_target_regret(self):
        regret = []
        for held_indices in itertools.combinations(range(12), 3):
            train = [g for i, g in enumerate(self.groups) if i not in held_indices]
            held = [self.groups[i] for i in held_indices]
            d = decide_static(feature_view(train), mean_labels(train, "language_bpb"), feature_view(held), "ridge_top1")
            regret.append(adjudicate(d, held)["metrics"]["eight_long"]["best_available_regret"])
        self.assertAlmostEqual(float(np.mean(regret)), .09788115530303029, places=14)
        self.assertGreater(float(np.mean(regret)), .06188644255050504)

    def test_production_authentication_rejects_changed_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "changed.json"
            p.write_bytes(INPUT.read_bytes() + b" ")
            with self.assertRaises(StaticProtocolError):
                run_static(p)


if __name__ == "__main__":
    unittest.main()
