from copy import deepcopy
import unittest

import outcomes
import scenarios


class OutcomeTests(unittest.TestCase):
    def setUp(self):
        self.manifest, self.spec, _, _ = scenarios.scenario_contract()
        self.rows = scenarios.scenario_endpoints(self.manifest, self.spec, "late_memory_capable")
        ids = self.spec["candidate_ids"]
        self.memory = next(c["config_id"] for c in self.manifest["candidates"] if c["stratum"] == "BB")
        others = [c for c in ids if c != self.memory]
        self.choices = {"retains": [others[0], self.memory], "misses": others[:2], "unavailable": None}

    def test_complete_joint_gates_and_unavailable_choice(self):
        result = outcomes.adjudicate(self.spec, self.rows, self.choices)
        self.assertEqual(result["joint_qualified_config_ids"], [self.memory])
        self.assertTrue(result["policies"]["misses"]["excludes_any_joint_qualifier"])
        self.assertFalse(result["policies"]["retains"]["loses_all_joint_qualifiers"])
        self.assertIsNone(result["policies"]["unavailable"]["language_regret_bpb"])

    def test_one_failed_seed_prevents_configuration_pass(self):
        row = next(r for r in self.rows if r["config_id"] == self.memory)
        row["memory"]["revision"] = 0
        result = outcomes.adjudicate(self.spec, self.rows, self.choices)
        self.assertEqual(result["joint_qualified_count"], 0)
        self.assertIsNone(result["policies"]["misses"]["joint_qualifier_miss_rate"])

    def test_missing_failed_underbudget_are_incomplete(self):
        variants = []
        variants.append(self.rows[:-1])
        for field, value in (("status", "failed"), ("training_targets", 1), ("memory_examples", 1), ("memory", None)):
            rows = deepcopy(self.rows)
            rows[0][field] = value
            variants.append(rows)
        for rows in variants:
            result = outcomes.adjudicate(self.spec, rows, self.choices)
            self.assertEqual(result["status"], "incomplete")
            self.assertIsNone(result["joint_qualified_count"])
            self.assertIsNone(result["policies"]["misses"]["language_regret_bpb"])

    def test_historical_screening_does_not_become_adequate(self):
        spec = deepcopy(self.spec)
        spec.update(evidence_class="archived_development", data_role="historical_development", adequacy_status="screening_only")
        rows = deepcopy(self.rows)
        for row in rows:
            row["role"] = "historical_development"
        result = outcomes.adjudicate(spec, rows, self.choices)
        self.assertEqual(result["status"], "language_only_screening")
        self.assertIsNone(result["joint_qualified_count"])
        self.assertIsNotNone(result["policies"]["misses"]["language_regret_bpb"])

    def test_missing_memory_archive_not_zero_memory_failure(self):
        spec = deepcopy(self.spec)
        spec.update(evidence_class="archived_development", data_role="historical_development", adequacy_status="screening_only",
                    language_gate_bpb=None, memory_gates={}, minimum_training_targets=0, minimum_memory_examples=0)
        rows = deepcopy(self.rows)
        for row in rows:
            row.update(role="historical_development", memory=None, memory_examples=None)
        result = outcomes.adjudicate(spec, rows, self.choices)
        self.assertIsNone(result["joint_qualified_config_ids"])
        self.assertEqual(result["status"], "language_only_screening")

    def test_bad_identity_and_protected_inputs_rejected(self):
        for field, value in (("protected", True), ("role", "official_test"), ("resource_horizon", 40),
                             ("language_bpb", -1), ("language_bpb", float("nan")), ("seed", True)):
            rows = deepcopy(self.rows)
            rows[0][field] = value
            with self.assertRaises(ValueError):
                outcomes.adjudicate(self.spec, rows, self.choices)
        with self.assertRaises(ValueError):
            outcomes.adjudicate(self.spec, self.rows + [self.rows[0]], self.choices)

    def test_success_never_claims_savings(self):
        result = outcomes.adjudicate(self.spec, self.rows, self.choices)
        self.assertEqual(result["budget_credit_fraction"], 0)
        self.assertIsNone(result["realized_savings_fraction"])
        self.assertFalse(result["scientific_adequacy_independently_verified"])


if __name__ == "__main__":
    unittest.main()
