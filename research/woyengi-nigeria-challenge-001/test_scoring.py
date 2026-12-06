"""Synthetic engineering checks only; these are not model benchmarks."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from score_predictions import evaluate, load_dataset, load_predictions, normalize, paired_bootstrap, score


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def write(self, name, records):
        path = self.root / name
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
        return path

    def row(self, identifier, language="yo", session=None, task="text_exact", reference="ká"):
        return {"id": identifier, "language": language, "session_id": session or identifier,
                "task": task, "reference": reference}

    def run_evaluation(self, rows, left, right, repetitions=100):
        dataset = self.write("dataset.jsonl", rows)
        baseline = self.write("baseline.jsonl", [{"id": i, "prediction": p} for i, p in left.items()])
        candidate = self.write("candidate.jsonl", [{"id": i, "prediction": p} for i, p in right.items()])
        return evaluate(dataset, baseline, candidate, repetitions=repetitions, seed=7)

    def test_unicode_diacritics_case_and_punctuation(self):
        self.assertEqual(normalize("  ka\u0301\n ", "text_exact"), "ká")
        self.assertNotEqual(normalize("ka", "text_exact"), "ká")
        self.assertNotEqual(normalize("KÁ", "text_exact"), "ká")
        self.assertEqual(normalize("KA\u0301", "asr"), "ká")
        self.assertNotEqual(normalize("ká!", "asr"), "ká")

    def test_macro_language_wer_does_not_hide_imbalance(self):
        rows = [self.row(str(i), language="en" if i < 9 else "yo", task="asr", reference="a") for i in range(10)]
        baseline = {str(i): "a" for i in range(10)}
        candidate = dict(baseline, **{"9": "b"})
        result = self.run_evaluation(rows, baseline, candidate)["tasks"]["asr"]["candidate"]
        self.assertEqual(result["overall"]["corpus_wer"], .1)
        self.assertEqual(result["macro_language_wer"], .5)

    def test_missing_extra_and_duplicate_predictions_fail(self):
        dataset = {"one": self.row("one"), "two": self.row("two")}
        for records in ([{"id": "one", "prediction": "ká"}],
                        [{"id": i, "prediction": "ká"} for i in ("one", "two", "three")],
                        [{"id": i, "prediction": "ká"} for i in ("one", "one", "two")]):
            with self.subTest(records=records), self.assertRaises(ValueError):
                load_predictions(self.write("bad.jsonl", records), dataset)

    def test_duplicate_dataset_and_metadata_validation(self):
        cases = [[self.row("a"), self.row("a")], [dict(self.row("a"), language=" ")],
                 [dict(self.row("a"), reference=None)], [dict(self.row("a"), task="chat")]]
        for records in cases:
            with self.subTest(records=records), self.assertRaises(ValueError):
                load_dataset(self.write("bad-dataset.jsonl", records))

    def test_cluster_cannot_span_languages_or_tasks(self):
        for second in (self.row("b", language="en", session="s"),
                       self.row("b", session="s", task="asr")):
            with self.subTest(second=second), self.assertRaises(ValueError):
                load_dataset(self.write("mixed.jsonl", [self.row("a", session="s"), second]))

    def test_all_silence_has_no_wer_and_separate_hallucination(self):
        rows = [self.row("a", task="asr", reference=""), self.row("b", task="asr", reference=" \n")]
        task = self.run_evaluation(rows, {"a": "", "b": ""}, {"a": "voice", "b": ""})["tasks"]["asr"]
        self.assertIsNone(task["candidate"]["overall"]["corpus_wer"])
        self.assertIsNone(task["candidate"]["macro_language_wer"])
        self.assertEqual(task["candidate"]["overall"]["silence_hallucination_rate"], .5)
        self.assertIsNone(task["paired"]["overall"]["corpus_wer"]["ci95"])

    def test_paired_cluster_sampling_is_deterministic_and_keeps_rows_together(self):
        rows = [self.row("a", session="one"), self.row("b", session="one"),
                self.row("c", session="two"), self.row("d", session="two")]
        data = {r["id"]: r for r in rows}
        left = score(data, {"a": "ká", "b": "wrong", "c": "wrong", "d": "ká"})
        right = score(data, {"a": "wrong", "b": "ká", "c": "ká", "d": "wrong"})
        first = paired_bootstrap(data, left, right, list(data), "text_exact", 1, 200)
        again = paired_bootstrap(data, left, right, list(data), "text_exact", 1, 200)
        self.assertEqual(first, again)
        self.assertEqual(first["canonical_answer_exact_match"]["ci95"], [0, 0])
        self.assertEqual(first["session_clusters"], 2)
        self.assertFalse(first["insufficient_cluster_replication"])

    def test_zero_error_speech_and_wer_direction(self):
        rows = [self.row("a", task="asr", reference="one two"), self.row("b", task="asr", reference="three four")]
        good, bad = {"a": "one two", "b": "three four"}, {"a": "one x", "b": "three x"}
        task = self.run_evaluation(rows, bad, good)["tasks"]["asr"]
        comparison = task["paired"]["overall"]["corpus_wer"]
        self.assertEqual(comparison["delta"], -.5)
        self.assertEqual(comparison["ci95"], [-.5, -.5])
        self.assertEqual(task["candidate"]["overall"]["corpus_wer"], 0)

    def test_mixed_silence_bootstrap_does_not_condition_on_defined_draws(self):
        rows = [self.row("a", task="asr", reference="hello"), self.row("b", task="asr", reference="")]
        task = self.run_evaluation(rows, {"a": "hello", "b": ""}, {"a": "hello", "b": ""})["tasks"]["asr"]
        result = task["paired"]["overall"]["corpus_wer"]
        self.assertGreater(result["undefined_replicates"], 0)
        self.assertIsNone(result["ci95"])

    def test_cli_refuses_to_overwrite_input(self):
        path = self.write("original.jsonl", [self.row("a")])
        original = path.read_bytes()
        result = subprocess.run([sys.executable, str(Path(__file__).with_name("score_predictions.py")),
                                 "--dataset", str(path), "--baseline", str(path), "--candidate", str(path),
                                 "--output", str(path)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("must not overwrite", result.stderr)
        self.assertEqual(path.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
