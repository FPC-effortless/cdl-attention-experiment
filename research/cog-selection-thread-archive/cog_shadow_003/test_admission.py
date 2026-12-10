from copy import deepcopy
from itertools import combinations
import json
from pathlib import Path
import tempfile
import unittest

from admission import adjudicate_reviewed_shadow, assess_readiness, exact_random_reference, lock_reviewed_shadow
from integration_fixtures import mutate_receipt, rebind_review, synthetic_bundle
from numerical import synthetic_fixture as numerical_fixture
from selector import digest


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        self.bundle = synthetic_bundle()

    def assess(self):
        return assess_readiness(**self.bundle, synthetic_fixture_mode=True)

    def test_happy_path_binds_authenticated_order_and_complete_cohort(self):
        result = self.assess()
        self.assertTrue(result["ready_to_seal"], result["blockers"])
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root) / "commitment"
            audit = lock_reviewed_shadow(**self.bundle, output_dir=dest, synthetic_fixture_mode=True)
            decision = json.loads((dest / "decision.json").read_text())
            self.assertEqual(decision["policies"]["ridge"]["ranking"], result["selection"]["ranking"])
            self.assertEqual(len(decision["required_endpoint_inventory"]), 9)
            self.assertTrue(audit["synthetic_fixture_mode"])
            with self.assertRaises(FileExistsError):
                lock_reviewed_shadow(**self.bundle, output_dir=dest, synthetic_fixture_mode=True)

    def test_synthetic_evidence_cannot_bind_a_real_campaign_by_default(self):
        result = assess_readiness(**self.bundle)
        self.assertFalse(result["ready_to_seal"])
        self.assertIn("synthetic_evidence_cannot_bind_real_campaign", result["blockers"])

    def test_fixture_mode_requires_synthetic_campaign_name(self):
        self.bundle["plan"]["campaign_id"] = "REAL-CAMPAIGN"
        with self.assertRaisesRegex(ValueError, "synthetic campaign"):
            self.assess()

    def test_coefficient_claim_cannot_override_reconstructed_model(self):
        self.bundle["artifact"]["fit"]["coefficients"][0] += 0.01
        with self.assertRaisesRegex(ValueError, "reconstructed"):
            self.assess()

    def test_declared_scaler_must_match_artifact(self):
        self.bundle["plan"]["provenance"]["scaler_sha256"] = digest("different scaler")
        rebind_review(self.bundle)
        with self.assertRaisesRegex(ValueError, "scaler_sha256"):
            self.assess()

    def test_no_silent_removal_of_unsupported_candidate(self):
        self.bundle["descriptors"][0]["parameter_count"] = 100_000_000
        rebind_review(self.bundle)
        result = self.assess()
        self.assertIsNone(result["selection"]["ranking"])
        self.assertIn("ridge_abstained_out_of_domain", result["blockers"])
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root) / "must_not_exist"
            with self.assertRaisesRegex(ValueError, "not ready"):
                lock_reviewed_shadow(**self.bundle, output_dir=dest, synthetic_fixture_mode=True)
            self.assertFalse(dest.exists())

    def test_selector_and_training_cohorts_must_match(self):
        self.bundle["descriptors"].pop()
        with self.assertRaisesRegex(ValueError, "cohorts"):
            self.assess()

    def test_three_paired_seeds_required(self):
        self.bundle["plan"]["candidates"][0]["seeds"] = [11, 23]
        rebind_review(self.bundle)
        with self.assertRaisesRegex(ValueError, "three paired"):
            self.assess()

    def test_threshold_change_invalidates_frozen_review(self):
        self.bundle["plan"]["gates"][0]["threshold"] = 100
        self.bundle["plan"]["provenance"]["gate_manifest_sha256"] = digest(self.bundle["plan"]["gates"])
        with self.assertRaisesRegex(ValueError, "different plan"):
            self.assess()

    def test_revision_cannot_be_replaced_with_language_metric(self):
        self.bundle["review"]["gate_roles"]["revision"] = ["language_bpb"]
        with self.assertRaisesRegex(ValueError, "kind disagrees"):
            self.assess()

    def test_pending_adequacy_review_blocks_seal(self):
        self.bundle["review"]["review_status"] = "pending"
        self.assertIn("scientific_review_pending", self.assess()["blockers"])

    def test_missing_numerical_receipt_blocks_complete_cohort(self):
        cid = next(iter(self.bundle["numerical_receipts"]))
        del self.bundle["numerical_receipts"][cid]
        result = self.assess()
        self.assertFalse(result["ready_to_seal"])
        self.assertEqual(result["numerical"][cid]["status"], "not_run")

    def test_native_only_pass_does_not_qualify_different_candidates(self):
        cid = next(iter(self.bundle["numerical_contracts"]))
        contract, receipt = numerical_fixture()
        old_contract = self.bundle["numerical_contracts"][cid]
        contract["source_sha256"] = old_contract["source_sha256"]
        contract["data_manifest_sha256"] = old_contract["data_manifest_sha256"]
        self.bundle["numerical_contracts"][cid] = contract
        self.bundle["numerical_receipts"][cid] = receipt
        def update(data):
            data["source_sha256"] = contract["source_sha256"]
            data["data_manifest_sha256"] = contract["data_manifest_sha256"]
        mutate_receipt(self.bundle, cid, update)
        result = self.assess()
        self.assertTrue(result["numerical"][cid]["qualification_passed"])
        self.assertIn(f"numerical_scope_does_not_cover_candidate:{cid}", result["blockers"])

    def test_actual_numeric_mismatch_blocks_even_with_valid_hash(self):
        cid = next(iter(self.bundle["numerical_receipts"]))
        def alter(data):
            row = next(r for r in data["checks"] if r["kind"] == "parameter_delta")
            row["candidate"][0] = row["reference"][0] + 100.0
        mutate_receipt(self.bundle, cid, alter)
        result = self.assess()
        self.assertFalse(result["ready_to_seal"])
        self.assertEqual(result["numerical"][cid]["status"], "failed")

    def test_training_recipe_coverage_is_separate_from_numerical_pass(self):
        self.bundle["review"]["numerical_coverage"][0]["intended_precision_context_covered"] = False
        result = self.assess()
        self.assertFalse(result["ready_to_seal"])
        self.assertTrue(all(r["qualification_passed"] for r in result["numerical"].values()))

    def test_resource_reservation_cannot_shorten_training_targets(self):
        self.bundle["ledger"]["fits"][0]["required_training_targets"] = 10
        result = self.assess()
        self.assertTrue(result["resources"]["reservation_ready"])
        self.assertTrue(any("resource_exposure_binding_mismatch" in x for x in result["blockers"]))

    def test_resource_units_must_match_reviewed_targets(self):
        self.bundle["ledger"]["fits"][0]["exposure_unit"] = "subword_targets"
        self.assertTrue(any("resource_exposure_binding_mismatch" in x for x in self.assess()["blockers"]))

    def test_different_campaign_budget_rejected(self):
        self.bundle["ledger"]["campaign_id"] = "DIFFERENT-CAMPAIGN"
        with self.assertRaisesRegex(ValueError, "different campaign"):
            self.assess()

    def test_unreserved_funding_blocks_without_becoming_zero(self):
        self.bundle["ledger"]["funding"] = {"status": "unknown", "cap_amount": None, "currency": "USD", "evidence": None}
        result = self.assess()
        self.assertFalse(result["ready_to_seal"])
        self.assertIsNone(result["resources"]["total_cost"])

    def test_success_never_authorizes_launch_pruning_or_savings(self):
        result = self.assess()
        self.assertTrue(result["ready_to_seal"])
        self.assertFalse(result["launch_authorized"])
        self.assertFalse(result["automatic_live_pruning_enable"])
        self.assertFalse(result["external_timestamp_attested"])
        self.assertEqual(result["budget_credit_fraction"], 0.0)
        self.assertIsNone(result["realized_savings_fraction"])

    def test_changed_reservation_cannot_be_substituted_after_seal(self):
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root) / "commitment"
            audit = lock_reviewed_shadow(**self.bundle, output_dir=dest, synthetic_fixture_mode=True)
            self.bundle["ledger"]["funding"]["cap_amount"] += 100
            with self.assertRaisesRegex(ValueError, "binding changed"):
                adjudicate_reviewed_shadow(**self.bundle, output_dir=dest,
                    expected_integration_receipt=audit, endpoints=[])

    def test_unchanged_seal_still_treats_missing_outcomes_as_incomplete(self):
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root) / "commitment"
            audit = lock_reviewed_shadow(**self.bundle, output_dir=dest, synthetic_fixture_mode=True)
            result = adjudicate_reviewed_shadow(**self.bundle, output_dir=dest,
                expected_integration_receipt=audit, endpoints=[])
            self.assertEqual(result["status"], "incomplete")
            self.assertIsNone(result["policies"]["ridge"]["qualified_miss_rate"])

    def test_local_receipt_cannot_replace_independently_retained_receipt(self):
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root) / "commitment"
            audit = lock_reviewed_shadow(**self.bundle, output_dir=dest, synthetic_fixture_mode=True)
            changed = deepcopy(audit)
            changed["budget_credit_fraction"] = 0.45
            (dest / "integration_receipt.json").write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "independently retained"):
                adjudicate_reviewed_shadow(**self.bundle, output_dir=dest,
                    expected_integration_receipt=audit, endpoints=[])

    def test_stored_readiness_sidecar_cannot_differ_from_held_digest(self):
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root) / "commitment"
            audit = lock_reviewed_shadow(**self.bundle, output_dir=dest, synthetic_fixture_mode=True)
            path = dest / "readiness.json"
            changed = json.loads(path.read_text())
            changed["launch_authorized"] = True
            path.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "readiness sidecar"):
                adjudicate_reviewed_shadow(**self.bundle, output_dir=dest,
                    expected_integration_receipt=audit, endpoints=[])

    def test_stored_shadow_receipt_copy_cannot_change(self):
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root) / "commitment"
            audit = lock_reviewed_shadow(**self.bundle, output_dir=dest, synthetic_fixture_mode=True)
            path = dest / "receipt.json"
            changed = json.loads(path.read_text())
            changed["external_timestamp_attested"] = True
            path.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "shadow receipt copy"):
                adjudicate_reviewed_shadow(**self.bundle, output_dir=dest,
                    expected_integration_receipt=audit, endpoints=[])

    def test_exact_random_reference_matches_exhaustive_subset_oracle(self):
        for n in range(3, 9):
            choices = [set(c) for c in combinations(range(n), 2)]
            for q in range(1, n + 1):
                qualified = set(range(q))
                result = exact_random_reference(n, q)
                self.assertAlmostEqual(result["probability_excludes_any_qualified"],
                    sum(bool(qualified - c) for c in choices) / len(choices))
                self.assertAlmostEqual(result["probability_loses_all_qualified"],
                    sum(not bool(qualified & c) for c in choices) / len(choices))
                self.assertAlmostEqual(result["expected_qualified_retained"],
                    sum(len(qualified & c) for c in choices) / len(choices))
                self.assertAlmostEqual(result["expected_qualified_miss_rate"],
                    sum(len(qualified - c) / q for c in choices) / len(choices))

    def test_exact_random_reference_has_no_false_zero_qualifier_success(self):
        for q in (None, 0):
            result = exact_random_reference(12, q)
            self.assertIsNone(result["probability_excludes_any_qualified"])
            self.assertIsNone(result["expected_qualified_miss_rate"])
            self.assertFalse(result["is_confidence_interval"])

    def test_exact_random_reference_rejects_invalid_counts(self):
        for n, q in ((2, 1), (3, 4), (3, -1), (3, True), (3.0, 1)):
            with self.assertRaises(ValueError):
                exact_random_reference(n, q)


if __name__ == "__main__":
    unittest.main()
