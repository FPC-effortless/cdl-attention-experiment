"""Small synthetic engineering fixtures; no ML imports/downloads or model runs."""
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from run_baseline import (Budget, candidate_token_ids, measure_forward_calls, parse_label,
                          read_dataset, summarize, summarize_forward_timings)


class RunnerTests(unittest.TestCase):
    def test_parser_rejects_explanations_multiple_labels_and_thinking(self):
        for value, expected in (("A", "A"), ("\n b \n", "B"), ("D", "D"),
                                ("Answer: A", None), ("A or B", None), ("A.", None),
                                ("<think>reason</think>A", None), ("Ａ", None), ("", None)):
            with self.subTest(value=value):
                self.assertEqual(parse_label(value), expected)

    def test_budget_upper_bounds_and_positive_values(self):
        Budget().validate()
        for budget in (Budget(max_examples=0), Budget(max_new_tokens=17),
                       Budget(max_wall_seconds=float("nan")), Budget(max_errors=True),
                       Budget(max_examples=1.5)):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                budget.validate()

    def test_budget_prospective_reservations(self):
        budget = Budget(max_examples=2, max_input_tokens=4, max_new_tokens=3,
                        max_total_input_tokens=6, max_total_new_tokens=6, max_wall_seconds=10)
        self.assertIsNone(budget.stop_reason(0, 0, 0, 0, 4))
        self.assertEqual(budget.stop_reason(1, 4, 3, 2, 3), "total_input_token_budget")
        self.assertEqual(budget.stop_reason(1, 4, 4, 2), "total_output_token_budget")
        self.assertEqual(budget.stop_reason(2, 4, 3, 2), "example_budget")
        self.assertEqual(budget.stop_reason(0, 0, 0, 10), "walltime_budget")

    def test_boundary_tokens_must_preserve_prompt(self):
        table = {"prompt" + label: [7, 8, index + 10] for index, label in enumerate("ABCD")}
        self.assertEqual(candidate_token_ids(table.__getitem__, "prompt", [7, 8]),
                         {"A": 10, "B": 11, "C": 12, "D": 13})
        table["promptA"] = [7, 99]
        self.assertIsNone(candidate_token_ids(table.__getitem__, "prompt", [7, 8]))
        table["promptA"] = [7, 8, 10, 11]
        self.assertIsNone(candidate_token_ids(table.__getitem__, "prompt", [7, 8]))

    def test_hash_and_labels_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.jsonl"
            row = {"id": "x", "language": "yor", "session_id": "yor:x", "source_group_id": "x",
                   "prompt": "Synthetic engineering fixture", "reference": "A", "label": "A"}
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(read_dataset(path, digest), [row])
            with self.assertRaises(ValueError):
                read_dataset(path, "0" * 64)
            row["label"] = "B"
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_dataset(path, hashlib.sha256(path.read_bytes()).hexdigest())

    def test_reports_invalids_errors_and_incomplete_coverage(self):
        rows = [{"id": str(i), "language": "yor"} for i in range(4)]
        records = [{"id": "0", "language": "yor", "reference": "A", "prediction": "A", "error": None,
                    "choice_logits": {"status": "supported", "prediction": "A"}},
                   {"id": "1", "language": "yor", "reference": "A", "prediction": "__INVALID__", "error": None},
                   {"id": "2", "language": "yor", "reference": "A", "prediction": "__INVALID__", "error": {"type": "failure"}}]
        result = summarize(rows, records)
        self.assertFalse(result["complete_selected_panel"])
        language = result["by_language"]["yor"]
        self.assertEqual(language["coverage"], .75)
        self.assertEqual(language["invalid_generation_outputs"], 1)
        self.assertEqual(language["errors"], 1)
        self.assertIsNone(language["choice_accuracy"])

    def test_existing_output_directory_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = {"id": "x", "language": "eng", "session_id": "eng:x", "source_group_id": "x",
                   "prompt": "Synthetic engineering fixture", "reference": "A"}
            data = root / "data.jsonl"
            data.write_text(json.dumps(row) + "\n")
            before = data.read_bytes()
            result = subprocess.run([sys.executable, str(Path(__file__).with_name("run_baseline.py")),
                "--model", "example/fixture", "--revision", "a" * 40, "--dataset", str(data),
                "--dataset-sha256", hashlib.sha256(before).hexdigest(), "--output-dir", str(root)],
                capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(data.read_bytes(), before)
            self.assertFalse((root / "run_config.json").exists())

    def test_forward_hooks_measure_phases_and_are_removed_after_failure(self):
        class FakeModel:
            def __init__(self):
                self.removed = []
            def register_forward_pre_hook(self, function, **kwargs):
                self.pre = function
                return SimpleNamespace(remove=lambda: self.removed.append("pre"))
            def register_forward_hook(self, function, **kwargs):
                self.post = function
                return SimpleNamespace(remove=lambda: self.removed.append("post"))
        model, synchronizations = FakeModel(), []
        with self.assertRaisesRegex(RuntimeError, "fixture failure"):
            with measure_forward_calls(model, lambda: synchronizations.append(True), 4) as timings:
                for tokens in (4, 1, 2):
                    kwargs = {"input_ids": SimpleNamespace(shape=(1, tokens))}
                    model.pre(model, (), kwargs)
                    model.post(model, (), kwargs, object())
                raise RuntimeError("fixture failure")
        self.assertEqual(model.removed, ["pre", "post"])
        self.assertEqual(len(synchronizations), 6)
        self.assertEqual([r["phase"] for r in timings], ["prefill", "decode_single_token", "other"])
        summary = summarize_forward_timings(timings)
        self.assertEqual(summary["prefill_input_tokens"], 4)
        self.assertEqual(summary["single_token_decode_input_tokens"], 1)
        self.assertEqual(summary["other_forward_calls"], 1)

    def test_absent_prefill_timing_is_not_zero_measurement(self):
        result = summarize_forward_timings([])
        self.assertIsNone(result["prefill_forward_seconds"])
        self.assertIsNone(result["prefill_input_tokens"])
        self.assertEqual(result["single_token_decode_forward_calls"], 0)


if __name__ == "__main__":
    unittest.main()
