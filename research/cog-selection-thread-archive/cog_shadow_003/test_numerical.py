"""Synthetic receipt tests; these do not execute a model or numerical backend."""
from copy import deepcopy
import json
import unittest

from numerical import assess_numerics, canonical_json, sha256, summarize_current_evidence, synthetic_fixture


class NumericalAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.contract, self.receipt = synthetic_fixture()
        self.data = json.loads(self.receipt["raw_json"])

    def repack(self):
        # Only synthetic fixtures are edited. Real receipt digests are retained independently.
        self.receipt = {"raw_json": canonical_json(self.data)}
        self.contract["expected_receipt_sha256"] = sha256(self.receipt["raw_json"])

    def assess(self):
        self.repack()
        return assess_numerics(self.contract, self.receipt)

    def test_complete_synthetic_pass_has_no_training_authority(self):
        result = self.assess()
        self.assertEqual(result["status"], "passed")
        self.assertTrue(result["qualification_passed"])
        self.assertEqual(result["declared_evidence_class"], "synthetic_fixture")
        self.assertFalse(result["full_training_admitted"])
        self.assertEqual(result["expected_checks"], 15)

    def test_missing_receipt_is_not_run(self):
        result = assess_numerics(None, None)
        self.assertEqual(result["status"], "not_run")
        self.assertFalse(result["qualification_passed"])

    def test_future_candidate_scope_is_explicit_and_bound(self):
        contract, receipt = synthetic_fixture(scope="per_candidate_runtime_gate", config_id="synthetic_rotation")
        result = assess_numerics(contract, receipt)
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["admission_scope"], "per_candidate_runtime_gate")
        self.assertEqual(result["config_id"], "synthetic_rotation")
        self.assertEqual(result["expected_checks"], 17)
        self.assertFalse(result["full_training_admitted"])

    def test_native_scope_cannot_be_reassigned_to_another_candidate(self):
        self.contract["config_id"] = self.data["config_id"] = "rotation"
        self.assertEqual(self.assess()["status"], "invalid")

    def test_scope_and_candidate_drift_are_rejected(self):
        for key, bad in (("scope", "per_candidate_runtime_gate"), ("config_id", "rotation")):
            with self.subTest(key=key):
                original = self.data[key]
                self.data[key] = bad
                self.assertEqual(self.assess()["status"], "invalid")
                self.data[key] = original

    def test_future_scope_cannot_reuse_original_gate_id(self):
        contract, receipt = synthetic_fixture(scope="per_candidate_runtime_gate", config_id="synthetic_rotation")
        contract["gate_id"] = self.contract["gate_id"]
        self.assertEqual(assess_numerics(contract, receipt)["status"], "invalid")

    def test_diagnostic_complete_is_not_original_gate_execution(self):
        self.data.update(gate_execution="not_run", process_returncode=None, checks=[])
        result = self.assess()
        self.assertTrue(result["diagnostic_complete"])
        self.assertEqual(result["status"], "not_run")
        self.assertFalse(result["gate_executed"])

    def test_successful_process_without_comparisons_is_incomplete(self):
        self.data["checks"] = []
        self.assertEqual(self.assess()["status"], "incomplete")

    def test_summary_pass_flag_cannot_replace_comparisons(self):
        self.data["qualification_passed"] = True
        self.data["checks"] = []
        result = self.assess()
        self.assertEqual(result["status"], "invalid")
        self.assertFalse(result["qualification_passed"])

    def test_raw_digest_tampering_is_invalid(self):
        self.receipt["raw_json"] += " "
        result = assess_numerics(self.contract, self.receipt)
        self.assertEqual(result["status"], "invalid")
        self.assertIn("raw_receipt_digest_mismatch", result["blockers"])

    def test_source_data_recipe_identity_drift_is_invalid(self):
        for key in ("source_sha256", "data_manifest_sha256", "recipe_sha256"):
            with self.subTest(key=key):
                original = self.data[key]
                self.data[key] = "9" * 64
                self.assertEqual(self.assess()["status"], "invalid")
                self.data[key] = original

    def test_device_precision_and_gate_drift_are_invalid(self):
        for key, bad in (("device", "Blackwell"), ("precision", "bfloat16"), ("gate_id", "some-other-gate")):
            with self.subTest(key=key):
                original = self.data[key]
                self.data[key] = bad
                self.assertEqual(self.assess()["status"], "invalid")
                self.data[key] = original

    def test_changed_contract_device_does_not_relabel_original_gate(self):
        self.contract["device"] = self.data["device"] = "Blackwell"
        self.assertEqual(self.assess()["status"], "invalid")

    def test_contract_inventory_must_cover_both_updates_and_continuation(self):
        original = deepcopy(self.contract["expected_checks"])
        for phase in ("update1", "update2", "resume", "carry", "decode"):
            with self.subTest(phase=phase):
                self.contract["expected_checks"] = [x for x in original if x["phase"] != phase]
                self.assertEqual(self.assess()["status"], "invalid")
        self.contract["expected_checks"] = original

    def test_missing_resume_comparison_is_incomplete(self):
        self.data["checks"] = [x for x in self.data["checks"] if x["name"] != "resume.optimizer"]
        self.assertEqual(self.assess()["status"], "incomplete")

    def test_duplicate_check_is_invalid(self):
        self.data["checks"].append(deepcopy(self.data["checks"][0]))
        self.assertEqual(self.assess()["status"], "invalid")

    def test_unexpected_check_is_invalid(self):
        self.data["checks"][0]["name"] = "invented.check"
        self.assertEqual(self.assess()["status"], "invalid")

    def test_comparison_role_cannot_be_changed(self):
        self.data["checks"][0]["phase"] = "decode"
        self.assertEqual(self.assess()["status"], "invalid")

    def test_relaxed_tolerances_are_rejected(self):
        for kind in ("ordinary", "parameter_delta", "exact", "argmax"):
            with self.subTest(kind=kind):
                row = next(r for r in self.data["checks"] if r["kind"] == kind)
                original = row["atol"]
                row["atol"] = 1.0
                self.assertEqual(self.assess()["status"], "invalid")
                row["atol"] = original

    def test_failed_values_override_successful_exit(self):
        for kind in ("ordinary", "parameter_delta", "exact", "argmax"):
            with self.subTest(kind=kind):
                row = next(r for r in self.data["checks"] if r["kind"] == kind)
                original = row["candidate"][0]
                row["candidate"][0] += 1
                result = self.assess()
                self.assertEqual(result["status"], "failed")
                self.assertFalse(result["qualification_passed"])
                self.assertEqual(result["failed_checks"][0]["failed_values"], 1)
                row["candidate"][0] = original

    def test_original_update_absolute_boundary(self):
        row = next(r for r in self.data["checks"] if r["kind"] == "parameter_delta")
        row["reference"] = [0.0, 0.0]
        row["candidate"] = [1e-7, 0.0]
        self.assertEqual(self.assess()["status"], "passed")
        row["candidate"][0] = 1.001e-7
        self.assertEqual(self.assess()["status"], "failed")

    def test_original_backend_failure_cannot_be_overruled_by_python_replay(self):
        self.data["checks"][0]["original_backend_passed"] = False
        result = self.assess()
        self.assertEqual(result["status"], "failed")
        self.assertFalse(result["qualification_passed"])
        self.assertEqual(result["failed_checks"][0]["failed_values"], 0)
        self.assertFalse(result["failed_checks"][0]["original_backend_passed"])

    def test_per_check_original_backend_verdict_is_required_boolean(self):
        for bad in (None, 0, 1, "true"):
            self.data["checks"][0]["original_backend_passed"] = bad
            self.assertEqual(self.assess()["status"], "invalid")
        self.data["checks"][0].pop("original_backend_passed")
        self.assertEqual(self.assess()["status"], "invalid")

    def test_values_must_match_expected_count(self):
        self.data["checks"][0]["candidate"].pop()
        self.assertEqual(self.assess()["status"], "invalid")

    def test_boolean_and_string_values_are_not_numeric_measurements(self):
        for bad in (True, "0.25", None):
            self.data["checks"][0]["candidate"][0] = bad
            self.assertEqual(self.assess()["status"], "invalid")

    def test_nan_infinity_and_overflowed_json_numbers_are_invalid(self):
        for bad in ("NaN", "Infinity", "1e999"):
            raw = self.receipt["raw_json"].replace("0.25", bad, 1)
            self.contract["expected_receipt_sha256"] = sha256(raw)
            self.assertEqual(assess_numerics(self.contract, {"raw_json": raw})["status"], "invalid")

    def test_duplicate_json_key_is_invalid(self):
        raw = self.receipt["raw_json"].replace('{', '{"schema":"duplicate",', 1)
        self.contract["expected_receipt_sha256"] = sha256(raw)
        self.assertEqual(assess_numerics(self.contract, {"raw_json": raw})["status"], "invalid")

    def test_invalid_byte_predictions_rejected(self):
        row = next(r for r in self.data["checks"] if r["kind"] == "argmax")
        for bad in (-1, 256, 1.0):
            row["candidate"][0] = bad
            self.assertEqual(self.assess()["status"], "invalid")

    def test_nonzero_exit_cannot_pass(self):
        self.data["process_returncode"] = 1
        self.assertEqual(self.assess()["status"], "failed")

    def test_failed_to_complete_remains_incomplete_even_if_rows_present(self):
        self.data["gate_execution"] = "failed_to_complete"
        self.assertEqual(self.assess()["status"], "incomplete")

    def test_not_run_cannot_contain_gate_results(self):
        self.data["gate_execution"] = "not_run"
        self.data["process_returncode"] = None
        self.assertEqual(self.assess()["status"], "invalid")

    def test_arithmetic_overflow_cannot_pass(self):
        self.data["checks"][0]["reference"][0] = 1e308
        self.data["checks"][0]["candidate"][0] = -1e308
        self.assertEqual(self.assess()["status"], "invalid")


class CurrentStatusTests(unittest.TestCase):
    def fixture(self):
        handoff = canonical_json({"schema": "cog-structure-004-review-handoff-v1", "new_gpu_runs": 0,
            "execution_correction_qualified": False, "original_comparison_records": 5})
        original = canonical_json({"scope": "SYNTHETIC HISTORICAL SUMMARY", "source_commit": "synthetic",
            "arms": {"native": {"checks": 5, "status": "failed", "failed_by_category": {"adamw_delta": 2}}}})
        return handoff, original

    def test_no_new_run_keeps_old_failure_separate(self):
        h, o = self.fixture()
        result = summarize_current_evidence(h, o, sha256(h), sha256(o))
        self.assertEqual(result["new_original_gate_status"], "not_run")
        self.assertEqual(result["historical_evidence"]["failed_assertions"], 2)
        self.assertFalse(result["new_qualification_passed"])

    def test_status_requires_exact_record_digests(self):
        h, o = self.fixture()
        with self.assertRaises(ValueError):
            summarize_current_evidence(h + " ", o, sha256(h), sha256(o))

    def test_new_gpu_count_does_not_establish_pass(self):
        h, o = self.fixture()
        data = json.loads(h)
        data["new_gpu_runs"] = 1
        h = canonical_json(data)
        result = summarize_current_evidence(h, o, sha256(h), sha256(o))
        self.assertEqual(result["new_original_gate_status"], "receipt_required")
        self.assertFalse(result["new_qualification_passed"])

    def test_contradictory_no_run_handoff_is_rejected(self):
        h, o = self.fixture()
        data = json.loads(h)
        data["execution_correction_qualified"] = True
        h = canonical_json(data)
        with self.assertRaises(ValueError):
            summarize_current_evidence(h, o, sha256(h), sha256(o))


if __name__ == "__main__":
    unittest.main()
