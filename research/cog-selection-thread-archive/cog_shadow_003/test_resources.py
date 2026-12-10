"""Contract tests only; no neural training or real price assumptions."""
from copy import deepcopy
import hashlib
import json
import unittest

from resources import (NON_GPU_CATEGORIES, PHASES, assess_resources, declared,
                       structure003_template, synthetic_fixture, unknown)


def measured_fixture():
    ledger = synthetic_fixture()
    ledger["purpose"] = "measured"
    ledger["funding"] = {"cap_amount": None, "currency": "USD", "status": "unknown", "evidence": None}
    for f in ledger["fits"]:
        f.update(completion_status="complete", completed_training_targets=1000, completed_memory_examples=100)
    for a in ledger["allocations"]:
        a["status"] = "failed" if a["attempt_index"] == 1 else "complete"
        for q in a["phases"].values():
            q["status"] = "measured"
        a["billing"].update(method="invoice", rate_per_device_hour=unknown(),
                            invoice_amount=declared(0.1, status="measured"), invoice_line_id=a["allocation_id"])
    for c in ledger["non_gpu_charges"]:
        c["amount"]["status"] = "measured"
        c["invoice_line_id"] = c["charge_id"]
        for k in ("cpu_core_seconds", "storage_byte_seconds", "transfer_bytes"):
            c[k]["status"] = "measured"
    return ledger


def synthetic_expected_attempt_manifest(ledger):
    """Synthetic separately retained manifest, never evidence of real independence."""
    manifest = {"schema": "cog-shadow-attempt-inventory-v1", "campaign_id": ledger["campaign_id"],
                "allocation_ids": sorted(a["allocation_id"] for a in ledger["allocations"]),
                "invoice_line_ids": sorted([a["billing"]["invoice_line_id"] for a in ledger["allocations"]
                                             if a["billing"]["method"] == "invoice"]
                                            + [c["invoice_line_id"] for c in ledger["non_gpu_charges"]
                                               if c["amount"]["status"] == "measured"])}
    manifest["source_sha256"] = hashlib.sha256((json.dumps(manifest, sort_keys=True, separators=(",", ":"),
                                                           ensure_ascii=False, allow_nan=False) + "\n").encode()).hexdigest()
    return manifest


class ResourceContractTests(unittest.TestCase):
    def test_unbound_template_stays_null_and_blocked(self):
        r = assess_resources(structure003_template())
        self.assertEqual(r["planned_or_accounted_fits"], 12)
        self.assertFalse(r["reservation_ready"])
        self.assertIsNone(r["total_cost"])
        self.assertFalse(r["adequacy_declared_reviewed"])
        self.assertGreater(len(r["blockers"]), 20)

    def test_complete_synthetic_reservation_counts_full_retries(self):
        r = assess_resources(synthetic_fixture())
        self.assertTrue(r["reservation_ready"])
        self.assertAlmostEqual(r["total_cost"], 2.7)
        self.assertEqual(r["allocated_gpu_seconds_known_subtotal"], 840)
        self.assertEqual(r["training_gpu_seconds_known_subtotal"], 720)
        self.assertTrue(all(x["attempts_accounted"] == 2 for x in r["per_fit"]))
        self.assertTrue(all(x["gpu_cost_including_all_attempts"] == 0.2 for x in r["per_fit"]))

    def test_cohort_cross_product_must_match(self):
        r = assess_resources(synthetic_fixture(), [("alpha", 11), ("beta", 11), ("gamma", 23)])
        self.assertFalse(r["reservation_ready"])
        self.assertIn("cohort_does_not_match_expected_inventory", r["blockers"])

    def test_fixture_accepts_parent_inventory(self):
        pairs = [{"config_id": "a", "seed": 11}, {"config_id": "b", "seed": 23}, {"config_id": "c", "seed": 41}]
        self.assertTrue(assess_resources(synthetic_fixture(pairs), pairs)["reservation_ready"])

    def test_shared_setup_charged_once(self):
        r = assess_resources(synthetic_fixture())
        self.assertAlmostEqual(r["shared_gpu_cost_known_subtotal"], 0.1)
        self.assertAlmostEqual(sum(f["gpu_cost_including_all_attempts"] for f in r["per_fit"])
                               + r["shared_gpu_cost_known_subtotal"] + r["non_gpu_cost_known_subtotal"], r["total_cost"])

    def test_phases_cannot_exceed_or_hide_inclusive_time(self):
        for value in (59, 61):
            with self.subTest(value=value):
                l = synthetic_fixture()
                l["allocations"][1]["phases"]["training"]["value"] = value
                with self.assertRaises(ValueError):
                    assess_resources(l)

    def test_inclusive_bill_and_phase_money_rejected(self):
        l = synthetic_fixture()
        l["allocations"][1]["phase_amount"] = 0.1
        with self.assertRaises(ValueError):
            assess_resources(l)

    def test_rate_plus_invoice_doublecount_rejected(self):
        l = synthetic_fixture()
        l["allocations"][0]["billing"]["invoice_amount"] = declared(1, status="measured")
        with self.assertRaises(ValueError):
            assess_resources(l)

    def test_resource_pool_oversubscription_rejected(self):
        l = synthetic_fixture()
        l["allocations"][1]["start_seconds"] = 0
        l["allocations"][1]["end_seconds"] = 60
        with self.assertRaisesRegex(ValueError, "Oversubscribed"):
            assess_resources(l)

    def test_exact_boundary_handoff_allowed(self):
        self.assertTrue(assess_resources(synthetic_fixture())["reservation_ready"])

    def test_missing_hardware_time_or_rate_stays_incomplete(self):
        for field in ("hardware", "time", "rate"):
            with self.subTest(field=field):
                l = synthetic_fixture()
                if field == "hardware":
                    l["pools"][0]["hardware"] = None
                elif field == "time":
                    l["allocations"][0]["end_seconds"] = None
                else:
                    l["allocations"][0]["billing"]["rate_per_device_hour"] = unknown()
                r = assess_resources(l)
                self.assertFalse(r["costs_complete"])
                self.assertIsNone(r["total_cost"])

    def test_unknown_not_zero(self):
        l = synthetic_fixture()
        l["non_gpu_charges"][0]["amount"] = {"value": 0, "status": "unknown", "evidence": None}
        with self.assertRaises(ValueError):
            assess_resources(l)

    def test_negative_nonfinite_and_boolean_rejected(self):
        for value in (-1, float("nan"), float("inf"), True):
            with self.subTest(value=value):
                l = synthetic_fixture()
                l["allocations"][0]["billed_seconds"] = value
                with self.assertRaises(ValueError):
                    assess_resources(l)

    def test_missing_retry_budget_blocks_reservation(self):
        l = synthetic_fixture()
        l["allocations"] = [a for a in l["allocations"] if not (a["fit_id"] == "fit-0" and a["attempt_index"] == 2)]
        self.assertFalse(assess_resources(l)["reservation_ready"])

    def test_duplicate_attempt_rejected(self):
        l = synthetic_fixture()
        l["allocations"][2]["attempt_index"] = 1
        with self.assertRaises(ValueError):
            assess_resources(l)

    def test_failed_attempt_costs_retained_but_exposure_not_added(self):
        ledger = measured_fixture()
        r = assess_resources(ledger, expected_attempt_inventory=synthetic_expected_attempt_manifest(ledger))
        self.assertTrue(r["completion_ready"])
        self.assertAlmostEqual(r["total_cost"], 2.7)
        for f in r["per_fit"]:
            self.assertEqual(f["failed_attempts"], 1)
            self.assertEqual(f["completed_training_targets"], 1000)
            self.assertAlmostEqual(f["gpu_cost_including_all_attempts"], 0.2)

    def test_missing_endpoint_is_not_completed(self):
        l = measured_fixture()
        manifest = synthetic_expected_attempt_manifest(l)
        l["fits"][0]["completion_status"] = "failed"
        r = assess_resources(l, expected_attempt_inventory=manifest)
        self.assertTrue(r["costs_complete"])
        self.assertFalse(r["completion_ready"])

    def test_undertrained_fit_is_not_completed(self):
        l = measured_fixture()
        manifest = synthetic_expected_attempt_manifest(l)
        l["fits"][0]["completed_training_targets"] = 999
        self.assertFalse(assess_resources(l, expected_attempt_inventory=manifest)["completion_ready"])

    def test_measured_costs_require_invoice(self):
        l = measured_fixture()
        manifest = synthetic_expected_attempt_manifest(l)
        l["allocations"][0]["billing"].update(method="rate", rate_per_device_hour=declared(3), invoice_amount=unknown(), invoice_line_id=None)
        r = assess_resources(l, expected_attempt_inventory=manifest)
        self.assertFalse(r["costs_complete"])
        self.assertTrue(any(x.endswith(":actual_invoice_missing") for x in r["blockers"]))

    def test_estimated_phase_cannot_be_called_measured(self):
        l = measured_fixture()
        manifest = synthetic_expected_attempt_manifest(l)
        l["allocations"][0]["phases"]["bootstrap"]["status"] = "estimate"
        self.assertFalse(assess_resources(l, expected_attempt_inventory=manifest)["costs_complete"])

    def test_duplicate_invoice_line_rejected(self):
        l = measured_fixture()
        l["non_gpu_charges"][0]["invoice_line_id"] = l["allocations"][0]["billing"]["invoice_line_id"]
        with self.assertRaises(ValueError):
            assess_resources(l)

    def test_overlapping_non_gpu_coverage_rejected(self):
        l = synthetic_fixture()
        l["non_gpu_charges"][1]["covered_categories"] = l["non_gpu_charges"][0]["covered_categories"]
        with self.assertRaises(ValueError):
            assess_resources(l)

    def test_missing_category_not_free(self):
        l = synthetic_fixture()
        l["non_gpu_charges"].pop()
        self.assertIsNone(assess_resources(l)["total_cost"])

    def test_mixed_currency_rejected(self):
        l = synthetic_fixture()
        l["non_gpu_charges"][0]["currency"] = "NGN"
        with self.assertRaises(ValueError):
            assess_resources(l)

    def test_insufficient_or_missing_funding(self):
        l = synthetic_fixture()
        l["funding"]["cap_amount"] = 1
        self.assertFalse(assess_resources(l)["reservation_ready"])
        l["funding"] = {"cap_amount": None, "currency": "USD", "status": "unknown", "evidence": None}
        self.assertFalse(assess_resources(l)["reservation_ready"])

    def test_adequacy_not_inferred_from_complete_cost(self):
        l = synthetic_fixture()
        l["adequacy"] = {"status": "unknown", "rationale": None, "evidence": None}
        r = assess_resources(l)
        self.assertTrue(r["reservation_ready"])
        self.assertFalse(r["adequacy_declared_reviewed"])
        self.assertFalse(r["adequacy_independently_verified"])
        self.assertFalse(r["launch_authorized"])

    def test_success_never_creates_savings_credit(self):
        r = assess_resources(synthetic_fixture())
        self.assertEqual(r["budget_credit_fraction"], 0)
        self.assertIsNone(r["realized_savings_fraction"])
        for key, value in (("budget_credit_fraction", 0.45), ("realized_savings_fraction", 0)):
            l = synthetic_fixture()
            l[key] = value
            with self.assertRaises(ValueError):
                assess_resources(l)

    def test_zero_training_does_not_fund_complete_fit(self):
        l = synthetic_fixture()
        a = l["allocations"][1]
        a["phases"]["training"]["value"] = 0
        a["phases"]["idle"]["value"] = 60
        with self.assertRaises(ValueError):
            assess_resources(l)

    def test_unknown_flops_and_energy_are_exposed_separately(self):
        l = synthetic_fixture()
        l["training_flops"] = unknown()
        l["energy_joules"] = unknown()
        r = assess_resources(l)
        self.assertTrue(r["costs_complete"])
        self.assertFalse(r["resource_metrics_complete"])
        self.assertIsNone(r["training_flops"])
        self.assertIsNone(r["energy_joules"])

    def test_actual_labels_not_allowed_in_reservation(self):
        l = synthetic_fixture()
        l["fits"][0]["completion_status"] = "complete"
        l["fits"][0]["completed_training_targets"] = 1000
        with self.assertRaises(ValueError):
            assess_resources(l)

    def test_unknown_labels_not_allowed(self):
        l = synthetic_fixture()
        l["language_bpb"] = 2.0
        with self.assertRaises(ValueError):
            assess_resources(l)

    def test_finite_invoice_inputs_cannot_overflow_to_complete_infinite_cost(self):
        l = measured_fixture()
        for a in l["allocations"]:
            a["billing"]["invoice_amount"]["value"] = 1e308
        with self.assertRaisesRegex(ValueError, "Derived non-finite"):
            assess_resources(l, expected_attempt_inventory=synthetic_expected_attempt_manifest(l))

    def test_finite_resource_inputs_cannot_overflow_totals(self):
        l = measured_fixture()
        for c in l["non_gpu_charges"]:
            c["cpu_core_seconds"]["value"] = 1e308
        with self.assertRaisesRegex(ValueError, "Derived non-finite"):
            assess_resources(l, expected_attempt_inventory=synthetic_expected_attempt_manifest(l))

    def test_finite_rate_inputs_cannot_overflow_derived_product(self):
        l = synthetic_fixture()
        l["allocations"][0]["billing"]["rate_per_device_hour"]["value"] = 1e308
        with self.assertRaisesRegex(ValueError, "Derived non-finite"):
            assess_resources(l)

    def test_integer_quantities_too_large_for_arithmetic_rejected(self):
        l = synthetic_fixture()
        l["allocations"][0]["device_count"] = 10 ** 1000
        with self.assertRaises(ValueError):
            assess_resources(l)

    def test_reserved_attempt_is_not_actual_execution(self):
        l = measured_fixture()
        l["allocations"][1]["status"] = "reserved"
        with self.assertRaisesRegex(ValueError, "reserved attempt"):
            assess_resources(l)

    def test_estimates_do_not_complete_measured_resource_quantities(self):
        l = measured_fixture()
        l["non_gpu_charges"][0]["cpu_core_seconds"]["status"] = "estimate"
        r = assess_resources(l, expected_attempt_inventory=synthetic_expected_attempt_manifest(l))
        self.assertTrue(r["resource_metrics_declared_complete"])
        self.assertFalse(r["resource_metrics_complete"])
        self.assertFalse(r["resource_measurements_complete"])
        self.assertIn("training_flops:estimated_not_measured", r["resource_metric_gaps"])
        self.assertIn("energy_joules:estimated_not_measured", r["resource_metric_gaps"])

    def test_no_expected_inventory_means_declared_bill_only(self):
        r = assess_resources(measured_fixture())
        self.assertTrue(r["declared_costs_complete"])
        self.assertAlmostEqual(r["declared_total_cost"], 2.7)
        self.assertFalse(r["costs_complete"])
        self.assertFalse(r["completion_ready"])
        self.assertFalse(r["attempt_inventory_independently_bound"])
        self.assertFalse(r["complete_lifetime_accounting"])
        self.assertIsNone(r["total_cost"])

    def test_deleted_failed_attempts_cannot_hide_against_expected_inventory(self):
        l = measured_fixture()
        manifest = synthetic_expected_attempt_manifest(l)
        l["allocations"] = [a for a in l["allocations"] if a["attempt_index"] != 1]
        for a in l["allocations"]:
            if a["attempt_index"] == 2:
                a["attempt_index"] = 1
        r = assess_resources(l, expected_attempt_inventory=manifest)
        self.assertFalse(r["attempt_inventory_independently_bound"])
        self.assertFalse(r["costs_complete"])
        self.assertFalse(r["completion_ready"])
        self.assertIsNone(r["total_cost"])
        self.assertIn("attempt_or_invoice_inventory_differs_from_expected_manifest", r["blockers"])

    def test_changed_expected_manifest_digest_rejected(self):
        l = measured_fixture()
        manifest = synthetic_expected_attempt_manifest(l)
        manifest["allocation_ids"].pop()
        with self.assertRaisesRegex(ValueError, "source digest mismatch"):
            assess_resources(l, expected_attempt_inventory=manifest)

    def test_genuine_measurement_coverage_kept_separate_from_declared_estimates(self):
        l = measured_fixture()
        l["training_flops"]["status"] = "measured"
        l["energy_joules"]["status"] = "measured"
        r = assess_resources(l, expected_attempt_inventory=synthetic_expected_attempt_manifest(l))
        self.assertTrue(r["resource_metrics_declared_complete"])
        self.assertTrue(r["resource_measurements_complete"])
        self.assertTrue(r["attempt_inventory_independently_bound"])
        self.assertFalse(r["attempt_inventory_origin_independently_verified"])

    def test_measured_metrics_need_expected_attempt_coverage(self):
        l = measured_fixture()
        l["training_flops"]["status"] = "measured"
        l["energy_joules"]["status"] = "measured"
        r = assess_resources(l)
        self.assertTrue(r["resource_metrics_declared_complete"])
        self.assertFalse(r["resource_measurements_complete"])
        self.assertFalse(r["resource_metrics_complete"])

    def test_missing_allocations_cannot_complete_resource_coverage(self):
        l = measured_fixture()
        l["training_flops"]["status"] = "measured"
        l["energy_joules"]["status"] = "measured"
        l["allocations"] = []
        r = assess_resources(l, expected_attempt_inventory=synthetic_expected_attempt_manifest(l))
        self.assertFalse(r["resource_metrics_declared_complete"])
        self.assertFalse(r["resource_measurements_complete"])
        self.assertTrue(any(x.endswith(":no_allocation") for x in r["resource_inventory_gaps"]))

    def test_missing_category_cannot_complete_resource_coverage(self):
        l = measured_fixture()
        l["training_flops"]["status"] = "measured"
        l["energy_joules"]["status"] = "measured"
        l["non_gpu_charges"].pop()
        r = assess_resources(l, expected_attempt_inventory=synthetic_expected_attempt_manifest(l))
        self.assertFalse(r["resource_metrics_declared_complete"])
        self.assertFalse(r["resource_measurements_complete"])
        self.assertTrue(any(x.startswith("missing_category:") for x in r["resource_inventory_gaps"]))

    def test_expected_cohort_gap_cannot_complete_resource_coverage(self):
        l = measured_fixture()
        l["training_flops"]["status"] = "measured"
        l["energy_joules"]["status"] = "measured"
        r = assess_resources(l, [("different", 99)], synthetic_expected_attempt_manifest(l))
        self.assertFalse(r["resource_metrics_declared_complete"])
        self.assertFalse(r["resource_measurements_complete"])

    def test_missing_scientific_exposure_quantity_cannot_complete_resources(self):
        l = measured_fixture()
        l["training_flops"]["status"] = "measured"
        l["energy_joules"]["status"] = "measured"
        l["fits"][0]["completed_training_targets"] = None
        r = assess_resources(l, expected_attempt_inventory=synthetic_expected_attempt_manifest(l))
        self.assertFalse(r["resource_metrics_declared_complete"])
        self.assertFalse(r["resource_measurements_complete"])


if __name__ == "__main__":
    unittest.main()
