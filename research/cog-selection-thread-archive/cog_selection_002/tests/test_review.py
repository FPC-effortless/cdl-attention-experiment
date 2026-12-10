"""Independent adversarial review checks; no model training is performed."""
import copy
import unittest

from cogselect.accounting import REQUIRED_COST_CATEGORIES, complete_bill, historical_ledger, replay_cost
from cogselect.continuation import ARMS, POLICIES, SEEDS, make_schedules
from cogselect.evidence import load_walsh


class IndependentReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, _ = load_walsh()

    def rows(self, seed):
        return {r["arm"]: r for r in self.data["results"] if r["seed"] == seed}

    def test_all_decisions_invariant_to_terminal_outcome_and_cost_poisoning(self):
        for seed in SEEDS:
            rows = self.rows(seed)
            poison = copy.deepcopy(rows)
            for row in poison.values():
                row["observations"][-1]["validation"]["bpb"] = float("nan")
                row["observations"][-1]["targets"] = -999999
                row["training_seconds"] = -9999
                row["end_to_end_seconds"] = float("nan")
            for policy in POLICIES:
                with self.subTest(seed=seed, policy=policy):
                    self.assertEqual(make_schedules(rows, policy), make_schedules(poison, policy))

    def test_all_decisions_work_with_terminal_observation_absent(self):
        for seed in SEEDS:
            rows = self.rows(seed)
            prefix_only = copy.deepcopy(rows)
            for row in prefix_only.values():
                row["observations"] = row["observations"][:2]
            for policy in POLICIES:
                with self.subTest(seed=seed, policy=policy):
                    self.assertEqual(make_schedules(rows, policy), make_schedules(prefix_only, policy))

    def test_halving_cannot_use_eliminated_arm_later_observations(self):
        for seed in SEEDS:
            rows = self.rows(seed)
            for policy in ("successive_halving_5_3_2", "aggressive_halving_5_2_1"):
                original = make_schedules(rows, policy)
                survivors = original[0]["stages"][0]["survivors"]
                poison = copy.deepcopy(rows)
                for arm, row in poison.items():
                    if arm not in survivors:
                        row["observations"][1]["validation"]["bpb"] = float("nan")
                with self.subTest(seed=seed, policy=policy):
                    self.assertEqual(original, make_schedules(poison, policy))
                    self.assertLessEqual(set(original[0]["finalists"]), set(survivors))

    def test_prerun_random_needs_no_candidate_measurements(self):
        empty = {arm: {} for arm in ARMS}
        expected = make_schedules(empty, "random_prerun_2")
        for seed in SEEDS:
            self.assertEqual(expected, make_schedules(self.rows(seed), "random_prerun_2"))
        self.assertEqual(len(expected), 10)
        self.assertAlmostEqual(sum(s["probability"] for s in expected), 1.0)

    def test_prerun_random_does_not_pay_unstarted_prefixes(self):
        for seed in SEEDS:
            rows = self.rows(seed)
            for policy, expected_seconds, expected_starts in (
                ("random_prerun_2", 120, 2), ("random_prefix15_2", 165, 5)
            ):
                for schedule in make_schedules(rows, policy):
                    cost = replay_cost(rows, schedule["last_budget"])
                    self.assertEqual(cost["nominal_training_seconds"], expected_seconds)
                    self.assertEqual(cost["started_candidates"], expected_starts)
                    self.assertIsNone(cost["realized_savings"])
                    self.assertIsNone(cost["future_complete_cost_upper_bound"])
                    self.assertFalse(cost["local_interval_is_bound_on_future_cost"])

    def test_full_historical_duration_reconciliation_has_no_double_counting(self):
        ledger = historical_ledger(self.data)
        reconstructed = (ledger["training_loop_seconds"] + sum(ledger["phase_seconds"].values())
                         + ledger["local_unclassified_residual_seconds"])
        self.assertAlmostEqual(reconstructed, ledger["local_fit_wall_seconds"], places=10)
        self.assertFalse(ledger["duration_sum_is_end_to_end_wall"])
        self.assertIsNone(ledger["total_cost_usd"])

    def test_measured_expense_requires_receipt_and_scope(self):
        for extra in ({}, {"receipt": "example-receipt"}, {"scope": "example-scope"},
                      {"receipt": " ", "scope": "example-scope"}):
            with self.subTest(extra=extra):
                with self.assertRaises(ValueError):
                    complete_bill([{"category": REQUIRED_COST_CATEGORIES[0], "currency": "USD",
                                    "amount": 1.0, "status": "measured", **extra}])

    def test_unjustified_not_applicable_or_scenario_rejected(self):
        for status, amount in (("not_applicable", 0), ("scenario", 1)):
            with self.subTest(status=status):
                with self.assertRaises(ValueError):
                    complete_bill([{"category": REQUIRED_COST_CATEGORIES[0], "currency": "USD",
                                    "amount": amount, "status": status}])

    def test_declared_complete_bill_is_not_independently_verified(self):
        entries = [{"category": c, "currency": "USD", "amount": 1.0, "status": "measured",
                    "receipt": "synthetic-test-receipt", "scope": "synthetic accounting test only"}
                   for c in REQUIRED_COST_CATEGORIES]
        bill = complete_bill(entries)
        self.assertEqual(bill["total"], len(REQUIRED_COST_CATEGORIES))
        self.assertTrue(bill["complete"])
        self.assertTrue(bill["all_amounts_declared_measured_or_not_applicable"])
        self.assertFalse(bill["receipt_contents_independently_verified"])
        self.assertNotIn("is_measured_total", bill)

    def test_partial_bill_never_becomes_complete_total(self):
        bill = complete_bill([{"category": REQUIRED_COST_CATEGORIES[0], "currency": "USD",
                               "amount": 1.0, "status": "measured", "receipt": "synthetic-receipt",
                               "scope": "one category only"}])
        self.assertEqual(bill["known_subtotal"], 1)
        self.assertIsNone(bill["total"])
        self.assertFalse(bill["complete"])
        self.assertEqual(len(bill["missing_categories"]), len(REQUIRED_COST_CATEGORIES) - 1)


if __name__ == "__main__":
    unittest.main()
