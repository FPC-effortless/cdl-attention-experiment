#!/usr/bin/env python3
"""Local paired evaluation of canonical text answers and ASR transcripts."""
import argparse
import json
import random
import unicodedata
from collections import defaultdict
from pathlib import Path

NORMALIZERS = {
    "text_exact": "nfc_whitespace_v1",
    "asr": "nfc_casefold_nfc_whitespace_tokens_v1",
}


def normalize(value, task):
    value = unicodedata.normalize("NFC", value)
    if task == "asr":
        value = unicodedata.normalize("NFC", value.casefold())
    return " ".join(value.split())


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def load_jsonl(path):
    rows = {}
    with open(path, encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                raise ValueError(f"{path}:{line_no}: blank records are not allowed")
            row = json.loads(line, object_pairs_hook=_unique_keys)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: expected a JSON object")
            identifier = row.get("id")
            if not isinstance(identifier, str) or not identifier.strip():
                raise ValueError(f"{path}:{line_no}: id must be a nonempty string")
            if identifier in rows:
                raise ValueError(f"{path}:{line_no}: duplicate id {identifier!r}")
            rows[identifier] = row
    if not rows:
        raise ValueError(f"{path}: empty input")
    return rows


def load_dataset(path):
    rows = load_jsonl(path)
    clusters = {}
    for identifier, row in rows.items():
        for field in ("language", "session_id", "task"):
            value = row.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{identifier}: {field} must be a nonempty string")
        if row["task"] not in NORMALIZERS:
            raise ValueError(f"{identifier}: unsupported task {row['task']!r}")
        if not isinstance(row.get("reference"), str):
            raise ValueError(f"{identifier}: reference must be a string")
        entities = row.get("required_entities", [])
        if not isinstance(entities, list) or any(
            not isinstance(e, str) or not e.strip() for e in entities
        ):
            raise ValueError(f"{identifier}: required_entities must be a list of nonempty strings")
        identity = (row["language"], row["task"])
        previous = clusters.setdefault(row["session_id"], identity)
        if previous != identity:
            raise ValueError(f"Session {row['session_id']!r} spans languages or tasks")
    return rows


def load_predictions(path, dataset):
    rows = load_jsonl(path)
    missing, extra = set(dataset) - set(rows), set(rows) - set(dataset)
    if missing or extra:
        raise ValueError(f"Coverage mismatch: missing={sorted(missing)}, extra={sorted(extra)}")
    for identifier, row in rows.items():
        if not isinstance(row.get("prediction"), str):
            raise ValueError(f"{identifier}: prediction must be a string")
    return {identifier: row["prediction"] for identifier, row in rows.items()}


def edit_distance(reference, prediction):
    previous = list(range(len(prediction) + 1))
    for i, ref_token in enumerate(reference, 1):
        current = [i]
        for j, pred_token in enumerate(prediction, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (ref_token != pred_token)))
        previous = current
    return previous[-1]


def score(dataset, predictions):
    results = {}
    for identifier, row in dataset.items():
        ref = normalize(row["reference"], row["task"])
        pred = normalize(predictions[identifier], row["task"])
        words = len(ref.split())
        results[identifier] = {
            "exact": int(ref == pred), "words": words,
            "errors": edit_distance(ref.split(), pred.split()) if row["task"] == "asr" else 0,
            "silence_hallucination": int(not ref and bool(pred)),
        }
    return results


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def metrics(scores, ids, task):
    selected = [scores[i] for i in ids]
    name = "utterance_exact_match" if task == "asr" else "canonical_answer_exact_match"
    result = {"examples": len(ids), name: ratio(sum(s["exact"] for s in selected), len(ids))}
    if task == "asr":
        spoken = [s for s in selected if s["words"]]
        silent = [s for s in selected if not s["words"]]
        words, errors = sum(s["words"] for s in spoken), sum(s["errors"] for s in spoken)
        hallucinations = sum(s["silence_hallucination"] for s in silent)
        result.update(reference_words=words, word_errors=errors, corpus_wer=ratio(errors, words),
                      spoken_examples=len(spoken), silence_examples=len(silent),
                      silence_hallucinations=hallucinations,
                      silence_hallucination_rate=ratio(hallucinations, len(silent)))
    return result


def summarize(dataset, scores, ids, task):
    languages = sorted({dataset[i]["language"] for i in ids})
    by_language = {lang: metrics(scores, [i for i in ids if dataset[i]["language"] == lang], task)
                   for lang in languages}
    result = {"overall": metrics(scores, ids, task), "by_language": by_language}
    field = "corpus_wer" if task == "asr" else "canonical_answer_exact_match"
    values = [entry[field] for entry in by_language.values() if entry[field] is not None]
    result["macro_language_wer" if task == "asr" else "macro_language_exact_match"] = ratio(sum(values), len(values))
    result["macro_eligible_languages"] = len(values)
    return result


def percentile(values, fraction):
    values = sorted(values)
    position = (len(values) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def paired_bootstrap(dataset, left, right, ids, task, seed, repetitions):
    """Paired session-cluster resampling, stratified by language and task."""
    strata = defaultdict(lambda: defaultdict(list))
    for identifier in ids:
        row = dataset[identifier]
        strata[(row["language"], row["task"])][row["session_id"]].append(identifier)
    groups = [list(sessions.values()) for sessions in strata.values()]
    exact_name = "utterance_exact_match" if task == "asr" else "canonical_answer_exact_match"
    fields = [exact_name] + (["corpus_wer"] if task == "asr" else [])
    def differences(sample):
        a, b = metrics(left, sample, task), metrics(right, sample, task)
        return {field: b[field] - a[field] if a[field] is not None else None for field in fields}
    observed, draws = differences(ids), {field: [] for field in fields}
    rng = random.Random(seed)
    for _ in range(repetitions):
        sample = [identifier for clusters in groups for _ in clusters
                  for identifier in rng.choice(clusters)]
        for field, difference in differences(sample).items():
            if difference is not None:
                draws[field].append(difference)
    result = {"direction": "candidate_minus_baseline", "session_clusters": sum(map(len, groups)),
              "strata": len(groups), "bootstrap_repetitions": repetitions,
              "insufficient_cluster_replication": any(len(group) < 2 for group in groups)}
    for field in fields:
        values = draws[field]
        complete = len(values) == repetitions
        result[field] = {"delta": observed[field],
                         "ci95": [percentile(values, .025), percentile(values, .975)] if complete else None,
                         "valid_replicates": len(values),
                         "undefined_replicates": repetitions - len(values)}
    return result


def evaluate(dataset_path, baseline_path, candidate_path, repetitions=2000, seed=20261206):
    if not isinstance(repetitions, int) or repetitions < 1:
        raise ValueError("bootstrap repetitions must be a positive integer")
    dataset = load_dataset(dataset_path)
    left = score(dataset, load_predictions(baseline_path, dataset))
    right = score(dataset, load_predictions(candidate_path, dataset))
    report = {"schema": "woyengi_nigeria_scoring_v1", "normalizers": NORMALIZERS,
              "required_entities_scored": False, "bootstrap_seed": seed, "tasks": {}}
    for task in sorted({row["task"] for row in dataset.values()}):
        ids = sorted(i for i, row in dataset.items() if row["task"] == task)
        languages = sorted({dataset[i]["language"] for i in ids})
        report["tasks"][task] = {
            "baseline": summarize(dataset, left, ids, task),
            "candidate": summarize(dataset, right, ids, task),
            "paired": {"overall": paired_bootstrap(dataset, left, right, ids, task, seed, repetitions),
                       "by_language": {lang: paired_bootstrap(dataset, left, right,
                           [i for i in ids if dataset[i]["language"] == lang], task, seed, repetitions)
                           for lang in languages}},
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--bootstrap-reps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--output", help="Write JSON here; otherwise use stdout")
    args = parser.parse_args()
    inputs = {Path(p).resolve() for p in (args.dataset, args.baseline, args.candidate)}
    if args.output and Path(args.output).resolve() in inputs:
        parser.exit(2, "Scoring failed: output must not overwrite an input file\n")
    try:
        report = evaluate(args.dataset, args.baseline, args.candidate, args.bootstrap_reps, args.seed)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Scoring failed: {exc}\n")
    output = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        Path(args.output).write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
