from copy import deepcopy
import math
import random
import unittest

from policies import (advance, canonical_bytes, digest, initialize, policy_paths,
                      synthetic_batch, synthetic_manifest, validate_manifest)


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.manifest = synthetic_manifest()

    def completed(self, manifest=None):
        manifest = self.manifest if manifest is None else manifest
        state = initialize(manifest)
        for index in range(len(manifest["prefix_milestones"])):
            state = advance(manifest, state, synthetic_batch(manifest, index))
        return state

    def test_initial_choices_are_static_and_random_only(self):
        state = initialize(self.manifest)
        self.assertEqual(state["policies"]["ridge"]["finalists"], ["fast_a", "fast_b"])
        expected = random.Random(self.manifest["random_seed"]).sample(sorted(c["config_id"] for c in self.manifest["candidates"]), 2)
        self.assertEqual(state["policies"]["random_prerun"]["finalists"], expected)
        self.assertEqual(state["policies"]["prefix_loss"]["status"], "pending")
        self.assertEqual(state["policies"]["learning_curve"]["status"], "pending")

    def test_all_actual_arms_remain_required_after_virtual_elimination(self):
        state = self.completed()
        self.assertEqual(len(state["actual_required_config_ids"]), 5)
        self.assertFalse(state["actual_early_stopping_enabled"])
        self.assertTrue(state["actual_full_completion_required"])
        self.assertEqual(len(state["policies"]["successive_halving"]["finalists"]), 2)
        self.assertEqual(state["budget_credit_fraction"], 0)
        self.assertIsNone(state["realized_savings_fraction"])

    def test_state_and_batch_are_not_mutated(self):
        state = initialize(self.manifest)
        before = deepcopy(state)
        batch = synthetic_batch(self.manifest, 0)
        batch_before = deepcopy(batch)
        result = advance(self.manifest, state, batch)
        self.assertEqual(state, before)
        self.assertEqual(batch, batch_before)
        self.assertEqual(state["history_batches"], [])
        self.assertEqual(len(result["history_batches"]), 1)

    def test_input_order_does_not_change_decisions(self):
        first = initialize(self.manifest)
        batch = synthetic_batch(self.manifest, 0)
        self.assertEqual(advance(self.manifest, first, batch), advance(self.manifest, first, list(reversed(batch))))

    def test_future_milestone_cannot_be_revealed_early(self):
        with self.assertRaisesRegex(ValueError, "Future, terminal or out-of-order"):
            advance(self.manifest, initialize(self.manifest), synthetic_batch(self.manifest, 1))

    def test_terminal_data_rejected_from_observation_stream(self):
        batch = synthetic_batch(self.manifest, 0)
        for row in batch:
            row["milestone"] = self.manifest["terminal_horizon"]
        with self.assertRaisesRegex(ValueError, "terminal"):
            advance(self.manifest, initialize(self.manifest), batch)

    def test_no_extra_terminal_observation_after_final_prefix(self):
        state = self.completed()
        with self.assertRaisesRegex(ValueError, "endpoints are forbidden"):
            advance(self.manifest, state, synthetic_batch(self.manifest, 0))

    def test_terminal_loss_or_memory_label_fields_forbidden(self):
        for key in ("endpoint_bpb", "memory_score", "joint_qualified", "future_training_seconds"):
            batch = synthetic_batch(self.manifest, 0)
            batch[0][key] = 0
            with self.assertRaisesRegex(ValueError, "Observation fields"):
                advance(self.manifest, initialize(self.manifest), batch)

    def test_manifest_and_candidate_outcome_fields_forbidden(self):
        changed = deepcopy(self.manifest)
        changed["endpoint_labels"] = {}
        with self.assertRaisesRegex(ValueError, "outcomes are forbidden"):
            initialize(changed)
        changed = deepcopy(self.manifest)
        changed["candidates"][0]["memory_passed"] = True
        with self.assertRaisesRegex(ValueError, "metadata accepts"):
            initialize(changed)

    def test_missing_candidate_not_silently_removed(self):
        with self.assertRaisesRegex(ValueError, "Every actual candidate"):
            advance(self.manifest, initialize(self.manifest), synthetic_batch(self.manifest, 0)[:-1])

    def test_duplicate_candidate_and_foreign_candidate_rejected(self):
        for mode in ("duplicate", "foreign"):
            batch = synthetic_batch(self.manifest, 0)
            batch[-1]["config_id"] = batch[0]["config_id"] if mode == "duplicate" else "foreign"
            with self.assertRaisesRegex(ValueError, "Unexpected or duplicate"):
                advance(self.manifest, initialize(self.manifest), batch)

    def test_nonfinite_negative_and_boolean_observations_rejected(self):
        for key, value in (("language_bpb", float("nan")), ("language_bpb", float("inf")),
                           ("language_bpb", -1), ("language_bpb", True),
                           ("training_seconds", True), ("training_targets", 10.5), ("training_targets", False)):
            batch = synthetic_batch(self.manifest, 0)
            batch[0][key] = value
            with self.assertRaises(ValueError):
                advance(self.manifest, initialize(self.manifest), batch)

    def test_training_must_reach_rung_but_remain_preterminal(self):
        for value in (9.9, 100, 101):
            batch = synthetic_batch(self.manifest, 0)
            batch[0]["training_seconds"] = value
            with self.assertRaisesRegex(ValueError, "remain preterminal"):
                advance(self.manifest, initialize(self.manifest), batch)

    def test_targets_must_increase(self):
        state = advance(self.manifest, initialize(self.manifest), synthetic_batch(self.manifest, 0))
        batch = synthetic_batch(self.manifest, 1)
        batch[0]["training_targets"] = state["history_batches"][0][0]["training_targets"]
        with self.assertRaisesRegex(ValueError, "increase strictly"):
            advance(self.manifest, state, batch)

    def test_actual_time_must_increase_despite_nominal_rungs(self):
        first = synthetic_batch(self.manifest, 0)
        first[0]["training_seconds"] = 25
        state = advance(self.manifest, initialize(self.manifest), first)
        with self.assertRaisesRegex(ValueError, "increase strictly"):
            advance(self.manifest, state, synthetic_batch(self.manifest, 1))

    def test_state_mutation_rejected_even_with_recalculated_self_digest(self):
        state = advance(self.manifest, initialize(self.manifest), synthetic_batch(self.manifest, 0))
        state["policies"]["successive_halving"]["hypothetical_active_ids"] = ["memory_a", "memory_b", "fast_a"]
        state.pop("state_sha256")
        state["state_sha256"] = digest(state)
        with self.assertRaisesRegex(ValueError, "does not reproduce"):
            advance(self.manifest, state, synthetic_batch(self.manifest, 1))

    def test_manifest_change_after_initialization_rejected(self):
        state = initialize(self.manifest)
        self.manifest["random_seed"] += 1
        with self.assertRaisesRegex(ValueError, "does not reproduce"):
            advance(self.manifest, state, synthetic_batch(self.manifest, 0))

    def test_later_prefix_changes_do_not_rewrite_static_or_prefix_picks(self):
        state = advance(self.manifest, initialize(self.manifest), synthetic_batch(self.manifest, 0))
        original = {name: deepcopy(state["policies"][name]) for name in ("ridge", "random_prerun", "prefix_loss", "random_after_prefix")}
        batch = synthetic_batch(self.manifest, 1)
        for row in batch:
            row["language_bpb"] = 0 if row["config_id"].startswith("memory") else 100
        state = advance(self.manifest, state, batch)
        for name in original:
            self.assertEqual(state["policies"][name], original[name])

    def test_halving_never_reads_eliminated_arm_for_reentry(self):
        state = advance(self.manifest, initialize(self.manifest), synthetic_batch(self.manifest, 0))
        p = state["policies"]["successive_halving"]
        self.assertNotIn("memory_a", p["hypothetical_active_ids"])
        batch = synthetic_batch(self.manifest, 1)
        for row in batch:
            if row["config_id"].startswith("memory"):
                row["language_bpb"] = 0
        state = advance(self.manifest, state, batch)
        p = state["policies"]["successive_halving"]
        self.assertNotIn("memory_a", p["finalists"])
        self.assertNotIn("memory_b", p["decisions"][-1]["eligible_ids"])
        self.assertEqual(p["last_paid_milestone"]["memory_a"], 10)
        self.assertEqual(p["last_paid_milestone"]["fast_c"], 20)
        self.assertEqual(p["last_paid_milestone"]["fast_a"], 100)

    def test_random_controls_use_same_frozen_draw_with_different_cost_path(self):
        state = self.completed()
        self.assertEqual(state["policies"]["random_prerun"]["finalists"], state["policies"]["random_after_prefix"]["finalists"])
        paths = {p["policy_id"]: p["stages"] for p in policy_paths(self.manifest, state)}
        self.assertEqual(len(paths["random_prerun"]), 1)
        self.assertEqual(len(paths["random_after_prefix"]), 2)
        self.assertEqual(len(paths["random_after_prefix"][0]["active_ids"]), 5)

    def test_exact_tie_break_by_candidate_id(self):
        batch = synthetic_batch(self.manifest, 0)
        for row in batch:
            row["language_bpb"] = 2
        state = advance(self.manifest, initialize(self.manifest), batch)
        self.assertEqual(state["policies"]["prefix_loss"]["finalists"], ["fast_a", "fast_b"])

    def test_supported_ridge_requires_exact_whole_cohort(self):
        self.manifest["ridge"]["ranking"].pop()
        with self.assertRaisesRegex(ValueError, "exact complete cohort"):
            initialize(self.manifest)

    def test_unsupported_ridge_abstains_without_losing_actual_candidate(self):
        self.manifest["ridge"] = {"status": "abstain_out_of_domain", "ranking": None, "decision_sha256": digest("SYNTHETIC abstention")}
        state = self.completed()
        self.assertEqual(state["policies"]["ridge"]["status"], "abstained")
        self.assertEqual(len(state["actual_required_config_ids"]), 5)
        path = next(p for p in policy_paths(self.manifest, state) if p["policy_id"] == "ridge")
        self.assertIsNone(path["stages"])

    def test_ridge_checksum_does_not_claim_caller_authentication(self):
        self.assertFalse(initialize(self.manifest)["caller_rank_independently_verified"])

    def test_sparse_historical_curve_ineligible_at_initialization(self):
        self.manifest.update(prefix_milestones=[15, 30], terminal_horizon=60, prefix_cutoff=15,
                             halving_rungs=[{"milestone": 15, "survivors": 3}, {"milestone": 30, "survivors": 2}],
                             curve_cutoff=30, diversity_cutoff=15)
        state = initialize(self.manifest)
        self.assertEqual(state["policies"]["learning_curve"]["status"], "abstained")
        self.assertIn("four", state["policies"]["learning_curve"]["reason"])
        state = self.completed()
        self.assertIsNone(next(p for p in policy_paths(self.manifest, state) if p["policy_id"] == "learning_curve")["stages"])

    def test_curve_uses_four_points_without_terminal_outcome(self):
        state = self.completed()
        curve = state["policies"]["learning_curve"]
        self.assertEqual(curve["status"], "selected")
        self.assertTrue(all(x["prefix_points"] == 4 for x in curve["forecast"]["diagnostics"].values()))
        self.assertFalse(curve["forecast"]["calibrated_uncertainty"])
        paths = next(p["stages"] for p in policy_paths(self.manifest, state) if p["policy_id"] == "learning_curve")
        self.assertEqual([p["rung"] for p in paths], [10, 20, 30, 40, 100])

    def test_log_curve_known_function_forecast(self):
        state = initialize(self.manifest)
        for index in range(4):
            batch = synthetic_batch(self.manifest, index)
            for position, row in enumerate(batch):
                row["language_bpb"] = 4 + position - 0.5 * math.log(row["training_seconds"])
            state = advance(self.manifest, state, batch)
        pred = state["policies"]["learning_curve"]["forecast"]["predicted_language_bpb"]
        self.assertAlmostEqual(pred["fast_a"], 4 - 0.5 * math.log(100), places=11)

    def test_inverse_sqrt_curve_known_function_forecast(self):
        self.manifest["curve_form"] = "inverse_sqrt"
        state = initialize(self.manifest)
        for index in range(4):
            batch = synthetic_batch(self.manifest, index)
            for position, row in enumerate(batch):
                row["language_bpb"] = 1 + position + 3 / math.sqrt(row["training_seconds"])
            state = advance(self.manifest, state, batch)
        pred = state["policies"]["learning_curve"]["forecast"]["predicted_language_bpb"]
        self.assertAlmostEqual(pred["fast_a"], 1.3, places=11)

    def test_nonimproving_curve_uses_last_value(self):
        state = initialize(self.manifest)
        for index in range(4):
            batch = synthetic_batch(self.manifest, index)
            for row in batch:
                row["language_bpb"] = 1 + index
            state = advance(self.manifest, state, batch)
        curve = state["policies"]["learning_curve"]["forecast"]
        self.assertTrue(all(v == 4 for v in curve["predicted_language_bpb"].values()))
        self.assertTrue(all(v["used_constant_last_for_nonimproving_fit"] for v in curve["diagnostics"].values()))

    def test_noisy_curve_is_not_reported_calibrated(self):
        state = initialize(self.manifest)
        for index in range(4):
            batch = synthetic_batch(self.manifest, index)
            for row in batch:
                row["language_bpb"] += [0.1, -0.1, 0.12, -0.15][index]
            state = advance(self.manifest, state, batch)
        curve = state["policies"]["learning_curve"]["forecast"]
        self.assertGreater(curve["diagnostics"]["fast_a"]["prefix_residual_mae"], 0)
        self.assertFalse(curve["calibrated_uncertainty"])

    def test_diversity_reserves_declared_memory_stratum_without_memory_scores(self):
        state = self.completed()
        self.assertNotIn("memory_a", state["policies"]["prefix_loss"]["finalists"])
        self.assertIn("memory_a", state["policies"]["diversity_preserving"]["finalists"])
        self.assertEqual(state["policies"]["diversity_preserving"]["strata_without_declared_quota"], ["language"])

    def test_full_diversity_infeasible_when_three_groups_compete_for_two_slots(self):
        self.manifest["candidates"][0]["stratum"] = "attention"
        self.manifest["diversity_quotas"] = {"attention": 1, "language": 1, "memory": 1}
        state = self.completed()
        p = state["policies"]["diversity_preserving"]
        self.assertEqual(p["status"], "abstained")
        self.assertIn("infeasible", p["reason"])
        self.assertIsNone(next(p for p in policy_paths(self.manifest, state) if p["policy_id"] == "diversity_preserving")["stages"])

    def test_unavailable_stratum_abstains_instead_of_ignoring_quota(self):
        self.manifest["diversity_quotas"] = {"missing": 1}
        self.assertEqual(initialize(self.manifest)["policies"]["diversity_preserving"]["status"], "abstained")

    def test_quota_larger_than_available_group_abstains(self):
        self.manifest["candidates"][3]["stratum"] = "language"
        self.manifest["diversity_quotas"] = {"memory": 2}
        self.assertEqual(initialize(self.manifest)["policies"]["diversity_preserving"]["status"], "abstained")

    def test_pending_policy_path_unknown_not_zero(self):
        state = initialize(self.manifest)
        for p in policy_paths(self.manifest, state):
            if p["status"] == "pending":
                self.assertIsNone(p["stages"])

    def test_later_curve_abstention_preserves_all_previously_funded_prefixes(self):
        self.manifest["terminal_horizon"] = 1e101
        state = initialize(self.manifest)
        for index in range(4):
            batch = synthetic_batch(self.manifest, index)
            for row in batch:
                # Distinct finite times whose logarithms coincide numerically.
                # This is a numeric stress fixture, not a measured run.
                row["training_seconds"] = 1e100 + index * 2e84
            state = advance(self.manifest, state, batch)
        curve = state["policies"]["learning_curve"]
        self.assertEqual(curve["status"], "abstained")
        path = next(p for p in policy_paths(self.manifest, state) if p["policy_id"] == "learning_curve")
        self.assertEqual([s["rung"] for s in path["stages"]], [10, 20, 30, 40])
        self.assertTrue(all(len(s["active_ids"]) == 5 for s in path["stages"]))
        self.assertFalse(path["final_horizon_reached"])
        self.assertIsNone(curve["finalists"])

    def test_pending_halving_retains_known_first_stage_cost_path(self):
        state = advance(self.manifest, initialize(self.manifest), synthetic_batch(self.manifest, 0))
        path = next(p for p in policy_paths(self.manifest, state) if p["policy_id"] == "successive_halving")
        self.assertEqual(path["status"], "pending")
        self.assertEqual(path["stages"], [{"rung": 10, "active_ids": sorted(state["actual_required_config_ids"])}])
        self.assertFalse(path["final_horizon_reached"])

    def test_cost_stages_are_funded_before_selection_and_never_reenter(self):
        state = self.completed()
        p = next(p for p in policy_paths(self.manifest, state) if p["policy_id"] == "successive_halving")
        self.assertEqual([len(s["active_ids"]) for s in p["stages"]], [5, 3, 2])
        self.assertEqual([s["rung"] for s in p["stages"]], [10, 20, 100])
        self.assertTrue(all(set(b["active_ids"]) <= set(a["active_ids"]) for a, b in zip(p["stages"], p["stages"][1:])))

    def test_bad_manifest_rungs_and_basis_rejected(self):
        changes = [{"prefix_milestones": [10, 30, 20, 40]}, {"prefix_milestones": [10, 20, 30, 100]},
                   {"curve_form": "choose_best_after_endpoints"}, {"curve_cutoff": 99},
                   {"halving_rungs": [{"milestone": 10, "survivors": 3}, {"milestone": 20, "survivors": 3}]}]
        for change in changes:
            changed = deepcopy(self.manifest)
            changed.update(change)
            with self.assertRaises(ValueError):
                initialize(changed)

    def test_observation_seed_mode_is_explicit(self):
        for mode, seeds in (("paired_seed_mean", [11]), ("single_seed", [11, 23]), ("paired_seed_mean", [11, 11, 23])):
            changed = deepcopy(self.manifest)
            changed.update(observation_mode=mode, seed_ids=seeds)
            with self.assertRaises(ValueError):
                initialize(changed)
        self.manifest.update(observation_mode="paired_seed_mean", seed_ids=[11, 23, 41])
        self.assertFalse(initialize(self.manifest)["seed_aggregation_independently_verified"])

    def test_hypothetical_memory_winner_can_remain_actual_required_after_cut(self):
        # The endpoint/capability fact intentionally exists only in this test's
        # adjudicator-side variable; it is never supplied to a policy.
        hypothetical_late_qualified = "memory_a"
        state = self.completed()
        self.assertNotIn(hypothetical_late_qualified, state["policies"]["successive_halving"]["finalists"])
        self.assertIn(hypothetical_late_qualified, state["actual_required_config_ids"])
        self.assertIn(hypothetical_late_qualified, state["policies"]["diversity_preserving"]["finalists"])


if __name__ == "__main__":
    unittest.main()
