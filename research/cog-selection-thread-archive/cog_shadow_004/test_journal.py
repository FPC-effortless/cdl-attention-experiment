from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import journal
import policies
import scenarios


class JournalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "journal"
        self.manifest, self.spec, self.provenance, self.binding = scenarios.scenario_contract()
        self.head = journal.start(self.manifest, self.spec, self.provenance, self.path, **self.binding)

    def prefixes(self):
        for i in range(4):
            self.head = journal.append_prefix(self.path, self.head, scenarios.scenario_prefix(self.manifest, i))

    def test_authenticated_ridge_required_no_supplied_permutation_bypass(self):
        altered = deepcopy(self.manifest)
        altered["ridge"]["ranking"].reverse()
        with self.assertRaisesRegex(ValueError, "authenticated selector"):
            journal.start(altered, self.spec, self.provenance, Path(self.tmp.name) / "bad", **self.binding)

    def test_complete_pairing_required_before_mean(self):
        rows = scenarios.scenario_prefix(self.manifest, 0)
        rows.pop()
        with self.assertRaisesRegex(ValueError, "Missing required raw seed"):
            journal.append_prefix(self.path, self.head, rows)

    def test_one_seed_regression_cannot_hide_inside_increasing_mean(self):
        self.head = journal.append_prefix(self.path, self.head, scenarios.scenario_prefix(self.manifest, 0))
        rows = scenarios.scenario_prefix(self.manifest, 1)
        rows[0]["training_targets"] = 500
        with self.assertRaisesRegex(ValueError, "One seed"):
            journal.append_prefix(self.path, self.head, rows)

    def test_future_endpoint_and_memory_fields_rejected_from_prefix(self):
        for field in ("endpoint_bpb", "memory", "final_rank"):
            rows = scenarios.scenario_prefix(self.manifest, 0)
            rows[0][field] = 0
            with self.assertRaisesRegex(ValueError, "Only current raw"):
                journal.append_prefix(self.path, self.head, rows)

    def test_out_of_order_prefix_rejected(self):
        with self.assertRaisesRegex(ValueError, "Future, terminal"):
            journal.append_prefix(self.path, self.head, scenarios.scenario_prefix(self.manifest, 1))

    def test_terminal_outcomes_not_accepted_before_choices_complete(self):
        with self.assertRaisesRegex(ValueError, "frozen"):
            journal.append_endpoints(self.path, self.head, scenarios.scenario_endpoints(self.manifest, self.spec, "late_memory_capable"))

    def test_changed_file_detected_against_retained_head(self):
        p = self.path / "event_0000.json"
        record = json.loads(p.read_text())
        record["state"]["policies"]["ridge"]["finalists"].reverse()
        p.write_bytes(policies.canonical_bytes(record))
        with self.assertRaisesRegex(ValueError, "retained head"):
            journal.load(self.path, self.head)

    def test_stale_head_and_overwrite_prevented(self):
        old = self.head
        self.head = journal.append_prefix(self.path, self.head, scenarios.scenario_prefix(self.manifest, 0))
        with self.assertRaisesRegex(ValueError, "inventory"):
            journal.append_prefix(self.path, old, scenarios.scenario_prefix(self.manifest, 0))
        with self.assertRaises(FileExistsError):
            journal.start(self.manifest, self.spec, self.provenance, self.path, **self.binding)

    def test_offline_receipt_cannot_claim_prospective_commitment(self):
        head = deepcopy(self.head)
        head["prospective_commitment"] = True
        with self.assertRaisesRegex(ValueError, "prospective"):
            journal.load(self.path, head)

    def test_protected_roles_cannot_enter_contract(self):
        spec = deepcopy(self.spec)
        spec["data_role"] = "official_test"
        with self.assertRaisesRegex(ValueError, "protected"):
            journal.start(self.manifest, spec, self.provenance, Path(self.tmp.name) / "bad", **self.binding)

    def test_protected_endpoint_rejected(self):
        self.prefixes()
        rows = scenarios.scenario_endpoints(self.manifest, self.spec, "late_memory_capable")
        rows[0]["protected"] = True
        with self.assertRaisesRegex(ValueError, "Protected"):
            journal.append_endpoints(self.path, self.head, rows)

    def test_terminal_exposure_reset_or_plateau_cannot_hide_in_cohort_mean(self):
        self.prefixes()
        for count in (1000, 4000):
            rows = scenarios.scenario_endpoints(self.manifest, self.spec, "late_memory_capable")
            rows[0]["training_targets"] = count
            with self.assertRaisesRegex(ValueError, "every seed"):
                journal.append_endpoints(self.path, self.head, rows)

    def test_failed_endpoint_with_partial_exposure_remains_incomplete(self):
        self.prefixes()
        rows = scenarios.scenario_endpoints(self.manifest, self.spec, "late_memory_capable")
        rows[0].update(status="failed", training_targets=1000)
        self.head, result = journal.append_endpoints(self.path, self.head, rows)
        self.assertEqual(result["status"], "incomplete")
        self.assertIsNone(result["joint_qualified_count"])

    def test_future_memory_changes_do_not_change_any_choice(self):
        self.prefixes()
        before = journal.load(self.path, self.head)[-1]["state"]
        clone = Path(self.tmp.name) / "second"
        second = journal.start(self.manifest, self.spec, self.provenance, clone, **self.binding)
        for i in range(4):
            second = journal.append_prefix(clone, second, scenarios.scenario_prefix(self.manifest, i))
        self.assertEqual(before, journal.load(clone, second)[-1]["state"])
        self.head, a = journal.append_endpoints(self.path, self.head, scenarios.scenario_endpoints(self.manifest, self.spec, "late_memory_capable"))
        second, b = journal.append_endpoints(clone, second, scenarios.scenario_endpoints(self.manifest, self.spec, "no_joint_qualifier"))
        self.assertEqual(a["joint_qualified_count"], 1)
        self.assertEqual(b["joint_qualified_count"], 0)
        self.assertTrue(a["policies"]["successive_halving"]["excludes_any_joint_qualifier"])
        self.assertFalse(a["policies"]["diversity_preserving"]["excludes_any_joint_qualifier"])
        self.assertIsNone(b["policies"]["successive_halving"]["joint_qualifier_miss_rate"])
        self.assertEqual(before, journal.load(self.path, self.head)[-1]["state"])
        with self.assertRaisesRegex(ValueError, "after endpoint"):
            journal.append_prefix(self.path, self.head, scenarios.scenario_prefix(self.manifest, 0))


if __name__ == "__main__":
    unittest.main()
