"""Boundary and independent numerical checks for the frozen ridge adapter."""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest

import selector


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "selector_fixtures" / "normalized.json"


def candidates():
    return [
        {"config_id": "future_native", "family": "cog", "temporal_pattern": "NN",
         "bank_mode": "native", "address_mode": "native", "parameter_count": 1077488},
        {"config_id": "future_slow", "family": "cog", "temporal_pattern": "SS",
         "bank_mode": "native", "address_mode": "native", "parameter_count": 1077494},
        {"config_id": "future_memory", "family": "cog", "temporal_pattern": "BB",
         "bank_mode": "presence", "address_mode": "factor", "parameter_count": 1075982},
    ]


class SelectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.artifact = selector.build_artifact(SOURCE)

    def rank(self, rows=None, artifact=None):
        return selector.rank_candidates(self.artifact if artifact is None else artifact,
                                        candidates() if rows is None else rows, SOURCE)

    def test_source_authentication_precedes_parse(self):
        with tempfile.TemporaryDirectory() as d:
            altered = Path(d) / "source.json"
            altered.write_bytes(SOURCE.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "pinned digest"):
                selector.build_artifact(altered)

    def test_complete_prior_seed_groups_language_only(self):
        rows = self.artifact["training_rows"]
        self.assertEqual(len(rows), 12)
        self.assertEqual(sum(len(r["seed_language_rows"]) for r in rows), 36)
        for row in rows:
            self.assertEqual([r["seed"] for r in row["seed_language_rows"]], [9501, 9511, 9529])
            for r in row["seed_language_rows"]:
                self.assertEqual(set(r), {"run_id", "seed", "language_bpb"})

    def test_full_data_fit_agrees_with_independent_numpy_equations(self):
        import numpy as np
        rows = self.artifact["training_rows"]
        x = np.array([[r["features"][f] for f in selector.FEATURES] for r in rows], dtype=float)
        y = np.array([np.mean([r["language_bpb"] for r in row["seed_language_rows"]]) for row in rows])
        center, scale = x.mean(axis=0), x.std(axis=0, ddof=0)
        scale = np.where(scale == 0, 1.0, scale)
        z = (x - center) / scale
        beta = np.linalg.solve(z.T @ z + 10.0 * np.eye(5), z.T @ (y - y.mean()))
        np.testing.assert_allclose(self.artifact["fit"]["coefficients"], beta, rtol=0, atol=1e-12)
        np.testing.assert_allclose(self.artifact["fit"]["center"], center, rtol=0, atol=1e-12)
        np.testing.assert_allclose(self.artifact["fit"]["scale"], scale, rtol=0, atol=1e-12)
        self.assertAlmostEqual(self.artifact["fit"]["intercept"], float(y.mean()), places=12)

    def test_mutated_coefficient_rejected_even_if_caller_rehashes(self):
        altered = deepcopy(self.artifact)
        altered["fit"]["coefficients"][0] += 0.1
        self.assertIsInstance(selector.digest(altered), str)
        with self.assertRaisesRegex(ValueError, "independently reconstructed"):
            self.rank(artifact=altered)

    def test_mutated_scaler_rejected(self):
        for field in ("center", "scale"):
            with self.subTest(field=field):
                altered = deepcopy(self.artifact)
                altered["fit"][field][0] += 0.1
                with self.assertRaises(ValueError):
                    self.rank(artifact=altered)

    def test_changed_training_label_rejected(self):
        altered = deepcopy(self.artifact)
        altered["training_rows"][0]["seed_language_rows"][0]["language_bpb"] += 0.1
        with self.assertRaises(ValueError):
            self.rank(artifact=altered)

    def test_changed_source_metadata_rejected(self):
        altered = deepcopy(self.artifact)
        altered["source"]["normalized_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            self.rank(artifact=altered)

    def test_authority_cannot_be_escalated(self):
        altered = deepcopy(self.artifact)
        altered["authority"]["early_stopping_authorized"] = True
        with self.assertRaises(ValueError):
            self.rank(artifact=altered)

    def test_support_cannot_be_forged(self):
        altered = deepcopy(self.artifact)
        altered["structural_support"][0]["features"]["parameter_count"] = 100_000_000
        with self.assertRaises(ValueError):
            self.rank(artifact=altered)

    def test_artifact_unknown_field_rejected(self):
        altered = deepcopy(self.artifact)
        altered["future_outcome"] = 0.01
        with self.assertRaises(ValueError):
            self.rank(artifact=altered)

    def test_save_is_exclusive_and_load_authenticates(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "ridge.json"
            selector.save_artifact(self.artifact, path, SOURCE)
            self.assertEqual(selector.load_artifact(path, SOURCE), self.artifact)
            with self.assertRaises(FileExistsError):
                selector.save_artifact(self.artifact, path, SOURCE)
            altered = json.loads(path.read_bytes())
            altered["fit"]["intercept"] += 0.01
            path.write_text(json.dumps(altered))
            with self.assertRaises(ValueError):
                selector.load_artifact(path, SOURCE)

    def test_outcome_fields_not_accepted(self):
        rows = candidates()
        rows[0]["language_bpb"] = 0.01
        with self.assertRaisesRegex(ValueError, "outcome fields are forbidden"):
            self.rank(rows)

    def test_nonfinite_bool_fractional_or_nonpositive_counts_rejected(self):
        for value in (float("nan"), float("inf"), True, 1077488.5, 0, -1):
            with self.subTest(value=value):
                rows = candidates()
                rows[0]["parameter_count"] = value
                with self.assertRaises(ValueError):
                    self.rank(rows)

    def test_unknown_architecture_family_abstains(self):
        for family in ("gqa", "gru", "transformer", "cog_geo"):
            with self.subTest(family=family):
                rows = candidates()
                rows[0]["family"] = family
                result = self.rank(rows)
                self.assertEqual(result["status"], "abstain_out_of_domain")
                self.assertIsNone(result["ranking"])
                self.assertIsNone(result["predictions_language_bpb"])

    def test_unknown_parameter_count_abstains_without_guessing(self):
        rows = candidates()
        rows[0].update(family="gqa", parameter_count=None)
        result = self.rank(rows)
        self.assertEqual(result["status"], "abstain_out_of_domain")
        affected = next(r for r in result["candidate_assessment"] if r["config_id"] == "future_native")
        self.assertIn("unbound_parameter_count", affected["reasons"])
        self.assertIn("family_not_in_historical_cog_factorial", affected["reasons"])
        self.assertIsNone(result["ranking"])

    def test_geometry_mechanisms_abstain(self):
        for temporal in ("HH", "rotation", "anisotropic"):
            with self.subTest(temporal=temporal):
                rows = candidates()
                rows[0].update(temporal_pattern=temporal, parameter_count=16_998_404)
                result = self.rank(rows)
                self.assertEqual(result["status"], "abstain_out_of_domain")
                self.assertIn("unmapped_temporal_mechanism", result["candidate_assessment"][1]["reasons"])

    def test_17m_100m_2b_counts_abstain_even_with_known_pattern(self):
        for n in (16_996_100, 100_000_000, 2_000_000_000):
            with self.subTest(n=n):
                rows = candidates()
                rows[0]["parameter_count"] = n
                result = self.rank(rows)
                self.assertEqual(result["status"], "abstain_out_of_domain")
                self.assertIsNone(result["ranking"])

    def test_inside_range_is_not_enough_for_unobserved_cell(self):
        rows = candidates()
        rows[0]["parameter_count"] = 1077224
        bounds = self.artifact["feature_bounds"]["parameter_count"]
        self.assertLessEqual(bounds["minimum"], 1077224)
        self.assertGreaterEqual(bounds["maximum"], 1077224)
        self.assertEqual(self.rank(rows)["status"], "abstain_out_of_domain")

    def test_unknown_bank_or_address_abstains(self):
        for field in ("bank_mode", "address_mode"):
            rows = candidates()
            rows[0][field] = "unmapped"
            self.assertEqual(self.rank(rows)["status"], "abstain_out_of_domain")

    def test_one_unsupported_arm_blocks_entire_ridge_order(self):
        rows = candidates()
        rows[2]["parameter_count"] = 100_000_000
        result = self.rank(rows)
        self.assertEqual(sum(r["supported"] for r in result["candidate_assessment"]), 2)
        self.assertIsNone(result["ranking"])
        self.assertIsNone(result["predictions_language_bpb"])

    def test_duplicate_features_report_tie_with_fixed_id_order(self):
        a = candidates()[0]
        b = dict(a, config_id="aaa_same_features")
        rows = [a, b, candidates()[2]]
        result = self.rank(rows)
        group = ["aaa_same_features", "future_native"]
        self.assertIn(group, result["duplicate_feature_groups"])
        self.assertIn(group, result["tie_groups"])
        self.assertLess(result["ranking"].index(group[0]), result["ranking"].index(group[1]))
        self.assertFalse(result["prospective_calibration_established"])

    def test_candidate_input_permutation_does_not_change_decision(self):
        self.assertEqual(self.rank(candidates()), self.rank(list(reversed(candidates()))))

    def test_duplicate_or_empty_id_rejected(self):
        for value in ("future_slow", "", "   "):
            rows = candidates()
            rows[0]["config_id"] = value
            with self.assertRaises(ValueError):
                self.rank(rows)

    def test_empty_cohort_rejected(self):
        with self.assertRaises(ValueError):
            self.rank([])

    def test_provenance_digest_semantics(self):
        result = self.rank()
        p = result["provenance"]
        self.assertEqual(p["artifact_sha256"], selector.digest(self.artifact))
        self.assertEqual(p["selector_manifest_sha256"], p["artifact_sha256"])
        self.assertEqual(p["training_source_sha256"], hashlib.sha256(SOURCE.read_bytes()).hexdigest())
        signature = result.pop("decision_sha256")
        self.assertEqual(signature, selector.digest(result))

    def test_valid_order_still_has_no_pruning_calibration_or_savings_authority(self):
        result = self.rank()
        self.assertEqual(result["status"], "ranked_structural_support_only")
        self.assertEqual(set(result["ranking"]), {r["config_id"] for r in candidates()})
        self.assertEqual(result["effect"], "priority_only")
        self.assertFalse(result["early_stopping_authorized"])
        self.assertFalse(result["prospective_calibration_established"])
        self.assertFalse(result["candidate_source_implementation_verified"])
        self.assertEqual(result["budget_credit_fraction"], 0)


if __name__ == "__main__":
    unittest.main()
