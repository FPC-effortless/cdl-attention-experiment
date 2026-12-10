from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from trajectory_cost import assess_trajectories, for_seed, from_walsh_archive, synthetic_ledger


def path(name, *stages, status="selected"):
    return {"policy_id": name, "status": status,
            "stages": [{"rung": rung, "active_ids": ids} for rung, ids in stages]}


class TrajectoryCostTests(unittest.TestCase):
    def setUp(self):
        self.ledger = synthetic_ledger()
        self.ids = ["a", "b", "c", "d", "e"]

    def assess(self, paths=None):
        return assess_trajectories(self.ledger, paths or [])

    def test_actual_full_panel_keeps_training_and_inclusive_wall_separate(self):
        actual = self.assess()["actual_all_arm"]
        self.assertEqual(actual["aggregate"]["training_seconds"]["total"], 900)
        self.assertEqual(actual["aggregate"]["training_gpu_seconds"]["total"], 900)
        self.assertEqual(actual["local_fit_seconds_sum"]["total"], 1005)
        self.assertEqual(actual["summed_local_and_shared_seconds"], 1010)
        self.assertEqual(actual["warmup_targets_not_scientific_exposure"]["total"], 1500)
        self.assertEqual(actual["aggregate"]["training_targets"]["total"], 90000)
        self.assertIsNone(actual["campaign_makespan_seconds"])

    def test_pre_run_random_has_no_prefix_charge_for_unchosen_arms(self):
        result = self.assess([path("random", (60, ["a", "b"]))])["hypothetical_policies"][0]
        self.assertEqual(result["recorded_work"]["aggregate"]["training_seconds"]["total"], 360)
        self.assertEqual(result["nominal_training_seconds"], 360)
        self.assertEqual(result["candidates_never_started"], ["c", "d", "e"])
        self.assertEqual(result["recorded_training_fraction_of_full_panel"], 0.4)

    def test_post_prefix_random_charges_every_prefix_incrementally(self):
        result = self.assess([path("screened_random", (15, self.ids), (60, ["a", "b"]))])["hypothetical_policies"][0]
        self.assertEqual(result["recorded_work"]["aggregate"]["training_seconds"]["total"], 495)
        self.assertEqual([s["incremental_training_seconds"]["total"] for s in result["stages"]], [225, 270])
        self.assertEqual(result["recorded_training_fraction_of_full_panel"], 0.55)
        self.assertEqual(result["recorded_work"]["aggregate"]["evaluation_targets"]["total"], 270)

    def test_successive_halving_uses_incremental_not_cumulative_stage_sums(self):
        result = self.assess([path("halving", (15, self.ids), (30, ["a", "b", "c"]), (60, ["a", "b"]))])["hypothetical_policies"][0]
        self.assertEqual([s["incremental_training_seconds"]["total"] for s in result["stages"]], [225, 135, 180])
        self.assertEqual(result["recorded_work"]["aggregate"]["training_seconds"]["total"], 540)
        self.assertEqual(result["last_paid_rung_by_candidate"], {"a": 60, "b": 60, "c": 30, "d": 15, "e": 15})

    def test_every_config_selection_expands_all_declared_seeds(self):
        result = self.assess([path("static", (60, ["a", "b"]))])["hypothetical_policies"][0]
        self.assertEqual(len(result["recorded_work"]["per_fit"]), 6)
        self.assertEqual({r["seed"] for r in result["recorded_work"]["per_fit"]}, {11, 23, 41})

    def test_actual_spend_is_invariant_to_hypothetical_selection(self):
        before = self.assess()["actual_all_arm"]
        after = self.assess([path("one", (60, ["a"])), path("all", (60, self.ids))])["actual_all_arm"]
        self.assertEqual(before, after)

    def test_counterfactual_never_claims_billing_makespan_or_savings(self):
        result = self.assess([path("random", (60, ["a", "b"]))])
        hypothetical = result["hypothetical_policies"][0]
        for field in ("complete_counterfactual_cost", "counterfactual_cost_upper_bound", "pause_resume_selector_overhead", "hypothetical_makespan_seconds", "realized_savings_fraction"):
            self.assertIsNone(hypothetical[field])
        self.assertEqual(hypothetical["budget_credit_fraction"], 0)
        self.assertFalse(result["actual_budget_is_reduced_by_virtual_policy"])
        self.assertIsNone(result["actual_all_arm"]["complete_campaign_cost"])

    def test_unknown_prefix_evaluation_time_does_not_become_zero(self):
        for trial in self.ledger["trials"]:
            trial["observations"][0]["evaluation_seconds"] = None
        result = self.assess([path("prefix", (15, self.ids), (60, ["a", "b"]))])["hypothetical_policies"][0]
        self.assertEqual(result["recorded_work"]["aggregate"]["training_seconds"]["total"], 495)
        self.assertIsNone(result["recorded_work"]["aggregate"]["evaluation_seconds"]["total"])
        self.assertTrue(all(r["incremental"]["evaluation_seconds"] is None for r in result["stages"][0]["per_fit_incremental"]))

    def test_pruned_arm_future_spend_does_not_enter_hypothetical_cost(self):
        base = self.assess([path("prefix", (15, self.ids), (60, ["a", "b"]))])["hypothetical_policies"][0]
        for trial in self.ledger["trials"]:
            if trial["config_id"] == "e":
                trial["observations"][-1]["training_seconds"] = 100
                trial["local_fit_seconds"] = 107
        result = self.assess([path("prefix", (15, self.ids), (60, ["a", "b"]))])
        self.assertEqual(result["hypothetical_policies"][0]["recorded_work"], base["recorded_work"])
        self.assertEqual(result["actual_all_arm"]["aggregate"]["training_seconds"]["total"], 1020)

    def test_mixed_active_device_counts_are_multiplied_once(self):
        self.ledger["candidates"][0].update(device_count=2, hardware="SECOND_SYNTHETIC_GPU")
        result = self.assess()["actual_all_arm"]["aggregate"]
        self.assertEqual(result["training_seconds"]["total"], 900)
        self.assertEqual(result["training_gpu_seconds"]["total"], 1080)
        self.assertEqual(result["training_gpu_seconds_by_hardware"]["SECOND_SYNTHETIC_GPU"]["total"], 360)
        self.assertEqual(result["training_gpu_seconds_by_hardware"]["SYNTHETIC_GPU"]["total"], 720)

    def test_unknown_device_count_preserves_unknown_gpu_total(self):
        self.ledger["candidates"][0]["device_count"] = None
        result = self.assess()["actual_all_arm"]
        self.assertEqual(result["aggregate"]["training_seconds"]["total"], 900)
        self.assertIsNone(result["aggregate"]["training_gpu_seconds"]["total"])
        self.assertFalse(result["complete_recorded_training"])

    def test_mixed_target_units_are_not_added_as_one_exposure(self):
        self.ledger["candidates"][0]["target_unit"] = "subword_targets"
        result = self.assess()["actual_all_arm"]["aggregate"]
        self.assertIsNone(result["training_targets"]["total"])
        self.assertIsNone(result["evaluation_targets"]["total"])
        self.assertEqual(result["training_targets_by_unit"]["subword_targets"]["total"], 18000)
        actual = self.assess()["actual_all_arm"]
        self.assertIsNone(actual["warmup_targets_not_scientific_exposure"]["total"])
        self.assertEqual(actual["warmup_targets_by_unit"]["subword_targets"]["total"], 300)

    def test_missing_fit_keeps_actual_total_unknown(self):
        self.ledger["trials"].pop()
        result = self.assess()["actual_all_arm"]
        self.assertFalse(result["complete_recorded_training"])
        self.assertIsNone(result["aggregate"]["training_seconds"]["total"])
        self.assertEqual(result["aggregate"]["training_seconds"]["known_subtotal"], 840)

    def test_failed_partial_fit_retains_latest_known_paid_work(self):
        trial = self.ledger["trials"][0]
        trial["status"] = "failed"
        trial["observations"].pop()
        result = self.assess()["actual_all_arm"]
        self.assertIsNone(result["aggregate"]["training_seconds"]["total"])
        self.assertEqual(result["aggregate"]["training_seconds"]["known_subtotal"], 870)
        self.assertTrue(any(r["reason"] == "full_endpoint_missing_latest_spend_retained" for r in result["missing"]))

    def test_missing_intermediate_policy_rung_is_not_interpolated(self):
        self.ledger["trials"][0]["observations"].pop(0)
        result = self.assess([path("prefix", (15, self.ids), (60, ["a", "b"]))])["hypothetical_policies"][0]
        self.assertEqual(result["status"], "incomplete_recorded_path")
        self.assertFalse(result["recorded_work"]["complete_recorded_training"])
        self.assertIsNone(result["recorded_training_fraction_of_full_panel"])

    def test_unavailable_policy_never_claims_zero_cost(self):
        result = self.assess([{"policy_id": "ridge", "status": "abstained", "reason": "unsupported domain", "stages": None}])["hypothetical_policies"][0]
        self.assertIsNone(result["recorded_work"])
        self.assertIsNone(result["nominal_training_seconds"])
        self.assertEqual(result["reason"], "unsupported domain")

    def test_paid_prefixes_survive_post_observation_abstention(self):
        paid = path("curve", (15, self.ids), (30, self.ids), status="abstained")
        paid["reason"] = "numeric fit unidentifiable"
        paid["final_horizon_reached"] = False
        result = self.assess([paid])["hypothetical_policies"][0]
        self.assertEqual(result["status"], "conditional_recorded_partial_path")
        self.assertEqual(result["recorded_work"]["aggregate"]["training_seconds"]["total"], 450)
        self.assertFalse(result["complete_selector_result"])
        self.assertIsNone(result["final_hypothetical_candidates"])
        self.assertIsNone(result["recorded_training_fraction_of_full_panel"])

    def test_selected_path_must_reach_terminal_horizon(self):
        with self.assertRaisesRegex(ValueError, "terminal horizon"):
            self.assess([path("bad", (15, self.ids))])

    def test_false_final_horizon_flag_rejected(self):
        record = path("bad", (60, ["a", "b"]))
        record["final_horizon_reached"] = False
        with self.assertRaisesRegex(ValueError, "horizon flag"):
            self.assess([record])

    def test_hypothetically_eliminated_candidate_cannot_reenter(self):
        with self.assertRaisesRegex(ValueError, "reenter"):
            self.assess([path("bad", (15, ["a", "b"]), (60, ["a", "c"]))])

    def test_duplicate_or_reversed_stages_rejected(self):
        for stages in (((30, self.ids), (15, ["a", "b"])), ((15, self.ids), (15, ["a", "b"]))):
            with self.assertRaisesRegex(ValueError, "increasing"):
                self.assess([path("bad", *stages)])

    def test_unrecorded_resource_rung_rejected(self):
        with self.assertRaisesRegex(ValueError, "recorded rung"):
            self.assess([path("bad", (16, self.ids), (60, ["a", "b"]))])

    def test_duplicate_trial_or_unknown_seed_rejected(self):
        self.ledger["trials"].append(deepcopy(self.ledger["trials"][0]))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.assess()
        self.ledger = synthetic_ledger()
        self.ledger["trials"][0]["seed"] = 999
        with self.assertRaisesRegex(ValueError, "seed"):
            self.assess()

    def test_decreasing_cumulative_counts_rejected(self):
        self.ledger["trials"][0]["observations"][1]["training_targets"] = 1
        with self.assertRaisesRegex(ValueError, "decreased"):
            self.assess()

    def test_known_training_seconds_must_reach_nominal_rung(self):
        for trial in self.ledger["trials"]:
            trial["observations"][0]["training_seconds"] = 0.0
        with self.assertRaisesRegex(ValueError, "reach its declared rung"):
            self.assess([path("prefix", (15, self.ids), (60, ["a", "b"]))])

    def test_known_target_counter_must_reach_target_rung(self):
        self.ledger["rung_unit"] = "training_targets"
        self.ledger["trials"][0]["observations"][0]["training_targets"] = 14
        with self.assertRaisesRegex(ValueError, "reach its declared rung"):
            self.assess()

    def test_unknown_rung_crossing_stays_unknown_not_zero(self):
        self.ledger["trials"][0]["observations"][0]["training_seconds"] = None
        result = self.assess([path("prefix", (15, self.ids), (60, ["d", "e"]))])["hypothetical_policies"][0]
        self.assertIsNone(result["recorded_work"]["aggregate"]["training_seconds"]["total"])
        self.assertEqual(result["status"], "incomplete_recorded_path")

    def test_four_point_curve_prefix_is_all_paid(self):
        self.ledger["rungs"] = [10, 20, 30, 40, 60]
        for trial in self.ledger["trials"]:
            trial["observations"] = [{"rung": r, "training_seconds": float(r), "training_targets": r * 100,
                "evaluation_seconds": float(i + 1), "evaluation_targets": (i + 1) * 10,
                "checkpoint_seconds": (i + 1) / 10} for i, r in enumerate(self.ledger["rungs"])]
            trial["local_fit_seconds"] = 70
            trial["full_phase_seconds"]["evaluation_seconds"] = 5
            trial["full_phase_seconds"]["checkpoint_seconds"] = 0.5
        result = self.assess([path("curve", (10, self.ids), (20, self.ids), (30, self.ids), (40, self.ids), (60, ["a", "b"]))])["hypothetical_policies"][0]
        self.assertEqual(result["recorded_work"]["aggregate"]["training_seconds"]["total"], 720)
        self.assertEqual([s["incremental_training_seconds"]["total"] for s in result["stages"]], [150, 150, 150, 150, 120])

    def test_nonfinite_boolean_and_fractional_target_counters_rejected(self):
        for field, value in (("training_seconds", float("nan")), ("training_seconds", float("inf")),
                             ("training_seconds", True), ("training_targets", 1.5)):
            self.ledger = synthetic_ledger()
            self.ledger["trials"][0]["observations"][0][field] = value
            with self.assertRaises(ValueError):
                self.assess()

    def test_finite_input_overflow_rejected(self):
        for trial in self.ledger["trials"]:
            trial["observations"][-1]["training_seconds"] = 1e308
            trial["local_fit_seconds"] = 1e308
        with self.assertRaisesRegex(ValueError, "overflow"):
            self.assess()

    def test_phase_double_counting_rejected(self):
        self.ledger["trials"][0]["full_phase_seconds"]["setup_seconds"] = 500
        with self.assertRaisesRegex(ValueError, "double count"):
            self.assess()

    def test_shared_events_cannot_duplicate_fit_totals(self):
        self.ledger["shared_events"][0]["included_in_fit_totals"] = True
        with self.assertRaisesRegex(ValueError, "double count"):
            self.assess()

    def test_final_evaluation_cumulative_counter_must_match_full_phase(self):
        self.ledger["trials"][0]["observations"][-1]["evaluation_seconds"] = 2.5
        with self.assertRaisesRegex(ValueError, "disagree"):
            self.assess()

    def test_outcomes_and_unknown_resource_fields_rejected(self):
        self.ledger["trials"][0]["observations"][0]["memory_score"] = 1.0
        with self.assertRaisesRegex(ValueError, "resource counters"):
            self.assess()

    def test_seed_view_excludes_shared_cost_without_mutating_full_panel(self):
        original = deepcopy(self.ledger)
        projected = for_seed(self.ledger, 11)
        self.assertEqual(self.ledger, original)
        self.assertEqual(len(projected["trials"]), 5)
        self.assertEqual(projected["shared_events"], [])
        result = assess_trajectories(projected, [path("prefix", (15, self.ids), (60, ["a", "b"]))])
        self.assertEqual(result["hypothetical_policies"][0]["nominal_training_seconds"], 165)
        self.assertEqual(result["actual_all_arm"]["aggregate"]["training_seconds"]["total"], 300)
        with self.assertRaises(ValueError):
            for_seed(self.ledger, 99)

    def test_pinned_archive_reproduces_full_measured_training_and_unknown_billing(self):
        archive = Path(__file__).parent / "historical_inputs/WALSH002_gpu_equal_time.json"
        ledger = from_walsh_archive(archive)
        actual = assess_trajectories(ledger, [])["actual_all_arm"]
        self.assertEqual(actual["expected_fits"], 15)
        self.assertAlmostEqual(actual["aggregate"]["training_seconds"]["total"], 901.140724092, places=5)
        self.assertAlmostEqual(actual["local_fit_seconds_sum"]["total"], 996.541713, places=5)
        self.assertEqual(actual["aggregate"]["training_targets"]["total"], 486866944)
        self.assertEqual(actual["warmup_targets_not_scientific_exposure"]["total"], 983040)
        replay = next(e for e in actual["shared_events"] if e["event_id"] == "same_session_replay")
        self.assertGreater(replay["evaluation_targets"], 0)
        self.assertIsNone(actual["recorded_fit_and_shared_evaluation_targets_by_unit"]["utf8_byte_targets"]["total"])
        self.assertTrue(all("Blackwell" in c["hardware"] for c in ledger["candidates"]))
        self.assertIsNone(actual["allocated_gpu_seconds"])
        self.assertIsNone(actual["complete_campaign_cost"])

    def test_archive_digest_change_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            changed = Path(root) / "altered.json"
            changed.write_text('{}')
            with self.assertRaisesRegex(ValueError, "digest"):
                from_walsh_archive(changed)


if __name__ == "__main__":
    unittest.main()
