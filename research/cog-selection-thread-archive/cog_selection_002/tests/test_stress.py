"""Counterexamples test policy guarantees without pretending to be experiments."""
import copy
import json
import unittest

from cogselect.policies import protected_select
from cogselect.stress import (
    ARMS, adjudicate_synthetic, freeze_synthetic_decisions, run_stress,
    synthetic_futures, synthetic_prefixes,
)


class SyntheticStressTests(unittest.TestCase):
    def setUp(self):
        self.decisions = freeze_synthetic_decisions()
        self.futures = synthetic_futures()

    def test_all_futures_have_the_identical_observed_prefix(self):
        result = run_stress()
        hashes = {s["shared_observed_prefix_sha256"] for s in result["scenarios"].values()}
        self.assertEqual(len(hashes), 1)
        for future in result["scenarios"].values():
            for name, decision in result["frozen_decisions"].items():
                self.assertEqual(future["adjudication"][name]["frozen_selected"], decision["selected"])

    def test_mutating_future_labels_cannot_change_decisions(self):
        before = copy.deepcopy(self.decisions)
        endpoints = copy.deepcopy(self.futures["late_joint_winner"]["endpoints"])
        for i, arm in enumerate(ARMS):
            endpoints[arm] = {"language_loss": float(100 - i), "memory_fraction": i / 10}
        adjudicate_synthetic(self.decisions, endpoints)
        self.assertEqual(self.decisions, before)
        self.assertEqual(freeze_synthetic_decisions(), before)

    def test_language_screening_loses_constructed_late_joint_winner(self):
        result = adjudicate_synthetic(self.decisions, self.futures["late_joint_winner"]["endpoints"])
        for policy in ("prefix_top2_at15", "successive_halving_5_3_2", "log_extrapolation_top2_at30",
                       "inverse_sqrt_extrapolation_top2_at30", "diverse_top2_at15", "diverse_top3_at15"):
            self.assertTrue(result[policy]["lost_all_qualified_candidates"])
        for policy in ("protected_memory_top2_at15", "protected_memory_top3_at15"):
            self.assertFalse(result[policy]["lost_all_qualified_candidates"])
            self.assertEqual(result[policy]["language_regret"], 0.0)

    def test_zero_language_regret_can_still_hide_memory_elimination(self):
        result = adjudicate_synthetic(self.decisions, self.futures["memory_only_benefit"]["endpoints"])
        standard = result["prefix_top2_at15"]
        self.assertEqual(standard["language_regret"], 0.0)
        self.assertTrue(standard["lost_all_qualified_candidates"])
        self.assertFalse(result["protected_memory_top2_at15"]["lost_all_qualified_candidates"])

    def test_protecting_a_family_does_not_protect_its_eventual_winner(self):
        result = adjudicate_synthetic(self.decisions, self.futures["winner_is_other_member_of_protected_family"]["endpoints"])
        for policy in ("protected_memory_top2_at15", "protected_memory_top3_at15"):
            self.assertIn("memory_a", self.decisions[policy]["selected"])
            self.assertNotIn("memory_b", self.decisions[policy]["selected"])
            self.assertTrue(result[policy]["lost_all_qualified_candidates"])

    def test_no_qualified_candidate_is_not_a_zero_error_success(self):
        result = adjudicate_synthetic(self.decisions, self.futures["no_late_benefit"]["endpoints"])
        for row in result.values():
            self.assertEqual(row["qualified_candidates_in_universe"], [])
            self.assertIsNone(row["lost_all_qualified_candidates"])
            self.assertIsNotNone(row["null_loss_indicator_reason"])

    def test_every_policy_charges_all_five_prefixes(self):
        for decision in self.decisions.values():
            self.assertEqual(set(decision["stop_budgets_seconds"]), set(ARMS))
            self.assertGreaterEqual(min(decision["stop_budgets_seconds"].values()), 15.0)
            self.assertEqual(sum(decision["stop_budgets_seconds"].values()), decision["nominal_training_seconds"])

    def test_nominal_schedule_accounts_for_different_rungs_and_finalists(self):
        expected = {"prefix_top2_at15": 165.0, "successive_halving_5_3_2": 180.0,
                    "log_extrapolation_top2_at30": 210.0, "inverse_sqrt_extrapolation_top2_at30": 210.0,
                    "protected_memory_top2_at15": 165.0, "protected_memory_top3_at15": 210.0}
        for name, value in expected.items():
            self.assertEqual(self.decisions[name]["nominal_training_seconds"], value)
        delta = self.decisions["protected_memory_top3_at15"]["nominal_training_seconds"] - self.decisions["prefix_top2_at15"]["nominal_training_seconds"]
        self.assertEqual(delta, 45.0)

    def test_insufficient_shortlist_cannot_satisfy_declared_reservations(self):
        at15 = {a: points[:1] for a, points in synthetic_prefixes().items()}
        with self.assertRaises(ValueError):
            protected_select(at15, 15.0, 3, ("dense", "attention", "compact", "memory"))

    def test_unknown_protected_family_cannot_silently_disappear(self):
        at15 = {a: points[:1] for a, points in synthetic_prefixes().items()}
        with self.assertRaises(ValueError):
            protected_select(at15, 15.0, 2, ("unobserved_memory",))

    def test_adjudication_rejects_incomplete_or_invalid_endpoints(self):
        endpoints = copy.deepcopy(self.futures["late_joint_winner"]["endpoints"])
        del endpoints["memory_b"]
        with self.assertRaises(ValueError):
            adjudicate_synthetic(self.decisions, endpoints)
        endpoints = copy.deepcopy(self.futures["late_joint_winner"]["endpoints"])
        endpoints["memory_a"]["memory_fraction"] = float("nan")
        with self.assertRaises(ValueError):
            adjudicate_synthetic(self.decisions, endpoints)

    def test_output_never_converts_scenarios_to_empirical_claims(self):
        result = run_stress()
        self.assertIsNone(result["empirical_false_elimination_rate"])
        self.assertIsNone(result["measured_savings"])
        self.assertFalse(result["scenario_frequencies_are_probabilities"])
        self.assertFalse(result["new_model_training_executed"])
        for row in result["frozen_decisions"].values():
            self.assertIsNone(row["actual_savings"])
            self.assertIsNone(row["complete_cost"])
        json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
