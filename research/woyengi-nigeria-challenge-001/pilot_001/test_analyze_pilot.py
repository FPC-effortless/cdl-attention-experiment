"""Synthetic analysis logic tests only; these are not model outcomes."""
import unittest
from analyze_pilot import MODEL_PINS, counts, paired_comparison, timing_memory, validate_model_identity


def fixture_rows(groups=2):
    return [{"id": f"{g}:{language}", "source_group_id": str(g), "language": language, "reference": "A"}
            for g in range(groups) for language in ("eng", "hau", "ibo", "yor")]


def record(prediction="A", error=None):
    return {"decoded_output": prediction, "error": error, "prompt_truncated": False,
            "choice_logits": {"status": "supported", "prediction": prediction}}


class AnalysisTests(unittest.TestCase):
    def test_fixed_denominator_preserves_invalid_error_and_missing(self):
        rows = fixture_rows(1)
        records = {rows[0]["id"]: record(), rows[1]["id"]: record("Answer: A"),
                   rows[2]["id"]: record(error={"type": "fixture failure"})}
        summary = counts(rows, records, "strict_generation")
        self.assertEqual((summary["correct"], summary["denominator"]), (1, 4))
        self.assertEqual((summary["invalid"], summary["error"], summary["missing"]), (1, 1, 1))
        self.assertEqual(summary["coverage"], .75)
        self.assertFalse(summary["complete_eligible_panel"])

    def test_bootstrap_keeps_all_translations_of_source_together(self):
        rows = fixture_rows()
        left = {r["id"]: record("A" if r["source_group_id"] == "0" else "B") for r in rows}
        right = {r["id"]: record("B" if r["source_group_id"] == "0" else "A") for r in rows}
        a, b = {"records": left, "provenance_available": True}, {"records": right, "provenance_available": True}
        first = paired_comparison(rows, a, b, "strict_generation", repetitions=500)
        self.assertEqual(first, paired_comparison(rows, a, b, "strict_generation", repetitions=500))
        self.assertEqual(first["delta"], 0)
        self.assertEqual(first["source_groups"], 2)
        self.assertEqual(first["ci95"], [-1, 1])

    def test_incomplete_or_unsupported_pairs_have_no_ci(self):
        rows = fixture_rows(1)
        a = {"records": {r["id"]: record() for r in rows}, "provenance_available": True}
        b = {"records": {r["id"]: record() for r in rows[:-1]}, "provenance_available": True}
        self.assertFalse(paired_comparison(rows, a, b, "strict_generation")["available"])
        b["records"][rows[-1]["id"]] = record()
        b["records"][rows[-1]["id"]]["choice_logits"] = {"status": "unsupported"}
        self.assertFalse(paired_comparison(rows, a, b, "restricted_choice")["available"])

    def test_timing_uses_valid_completed_responses_not_only_correct(self):
        records = {"good": dict(record(), generate_total_seconds=1, generated_tokens=2),
                   "wrong": dict(record("B"), generate_total_seconds=3, generated_tokens=2),
                   "invalid": dict(record("Answer A"), generate_total_seconds=100),
                   "error": dict(record(error={"type": "fixture"}), generate_total_seconds=100)}
        timing = timing_memory(records)
        self.assertEqual(timing["eligible_examples"], 2)
        self.assertEqual(timing["generate_total_seconds"]["mean"], 2)
        self.assertIsNone(timing["prefill_forward_seconds"]["median"])

    def test_model_identity_missing_is_unresolved_and_wrong_fails(self):
        expected = MODEL_PINS["baseline"]
        correct_config = dict(expected)
        correct_info = {"config_commit_hash": expected["revision"]}
        self.assertTrue(validate_model_identity(correct_config, correct_info, expected)["resolved"])
        for config, info in ((None, correct_info), ({"model": expected["model"]}, correct_info),
                             (correct_config, None), (correct_config, {"config_commit_hash": None})):
            with self.subTest(config=config, info=info):
                self.assertFalse(validate_model_identity(config, info, expected)["resolved"])
        for config, info in ((dict(correct_config, model="wrong/model"), correct_info),
                             (dict(correct_config, revision="main"), correct_info),
                             (dict(correct_config, revision="a" * 40), correct_info),
                             (correct_config, {"config_commit_hash": "b" * 40})):
            with self.subTest(config=config, info=info), self.assertRaises(ValueError):
                validate_model_identity(config, info, expected)


if __name__ == "__main__":
    unittest.main()
