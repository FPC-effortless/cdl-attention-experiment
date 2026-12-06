#!/usr/bin/env python3
"""Read-only analysis of the fixed 48-row AfriMMLU development pilot outputs.

Uses atomic examples/*.json as authoritative. No model imports or inference.
Writes only to a newly created output directory. No benchmark win is inferred.
"""
import argparse
import hashlib
import json
import math
import random
import re
import statistics
from collections import defaultdict
from pathlib import Path

DATASET_SHA256 = "60c29ebc5a058d10e1c0aaf27cfdf648993392f73604c51a2cba7c0d10e739fd"
RUNNER_SHA256 = "2983f901ef8f02838ac54f77ea50ffeb1f11962d0fc7b3e71963d4f044d2a81d"
PARSER_VERSION = "single_ascii_letter_case_insensitive_v1"
LABELS = ("A", "B", "C", "D")
LANGUAGES = {"eng", "hau", "ibo", "yor"}
SEED, REPETITIONS = 20261206, 10000
METHODS = ("strict_generation", "restricted_choice")
MODEL_PINS = {
    "baseline": {"model": "Qwen/Qwen3-1.7B", "revision": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"},
    "candidate": {"model": "hypaai/Hypa-Llama3.1-8b-SFT", "revision": "030c33bcd2f181750324395f419b6050f39a7cff"},
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique_keys)


def parse_label(text):
    stripped = text.strip()
    return stripped.upper() if stripped in LABELS + ("a", "b", "c", "d") else None


def load_panel(path):
    if digest(path) != DATASET_SHA256:
        raise ValueError("Dataset does not match the fixed pilot SHA256")
    rows = [json.loads(line, object_pairs_hook=unique_keys) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    if len(rows) != 48 or len({row["id"] for row in rows}) != 48:
        raise ValueError("Expected 48 unique dataset rows")
    groups = defaultdict(list)
    for row in rows:
        if row["reference"] not in LABELS:
            raise ValueError("Non-A-D reference")
        groups[row["source_group_id"]].append(row)
    if len(groups) != 12 or any(len(group) != 4 or {r["language"] for r in group} != LANGUAGES
                                or len({r["reference"] for r in group}) != 1 for group in groups.values()):
        raise ValueError("Expected 12 source groups with the same answer in four language versions")
    return rows


def validate_record(record, expected, index):
    for field in ("id", "language", "session_id", "source_group_id", "reference"):
        if record.get(field) != expected[field]:
            raise ValueError(f"Record identity/reference mismatch: {expected['id']} {field}")
    if record.get("index") != index:
        raise ValueError(f"Record index mismatch: {expected['id']}")
    if record.get("error") is None:
        if not isinstance(record.get("raw_output"), str) or not isinstance(record.get("decoded_output"), str):
            raise ValueError(f"Successful record lacks raw/decoded output: {expected['id']}")
        if record.get("prediction") != (parse_label(record["decoded_output"]) or "__INVALID__"):
            raise ValueError(f"Stored generation prediction differs from fixed parser: {expected['id']}")
    choice = record.get("choice_logits", {})
    if choice.get("status") == "supported":
        scores = choice.get("raw_logits", {})
        token_ids = choice.get("token_ids", {})
        if set(scores) != set(LABELS) or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in scores.values()):
            raise ValueError(f"Invalid supported choice logits: {expected['id']}")
        if set(token_ids) != set(LABELS) or len(set(token_ids.values())) != 4:
            raise ValueError(f"Nonunique supported choice tokens: {expected['id']}")
        if choice.get("prediction") != max(LABELS, key=lambda label: scores[label]):
            raise ValueError(f"Choice argmax mismatch: {expected['id']}")


def validate_model_identity(config, model_info, expected):
    """Missing identity stays unresolved; explicit mismatches fail analysis."""
    config, model_info = config or {}, model_info or {}
    unresolved = []
    for field in ("model", "revision"):
        value = config.get(field)
        if value is None or value == "":
            unresolved.append(f"Missing configured {field}")
            continue
        if field == "revision" and (not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{40}", value)):
            raise ValueError("Configured model revision must be a full lowercase 40-hex commit")
        if value != expected[field]:
            raise ValueError(f"Configured {field} does not match intended pilot pin")
    loaded = model_info.get("config_commit_hash")
    if loaded is None or loaded == "":
        unresolved.append("Loaded config_commit_hash is unavailable; loaded revision is unresolved")
    elif loaded != expected["revision"] or (config.get("revision") and loaded != config["revision"]):
        raise ValueError("Loaded config_commit_hash does not match configured and intended model revision")
    return {"expected": expected, "resolved": not unresolved, "unresolved_reasons": unresolved}


def load_run(directory, rows, expected_identity):
    directory = Path(directory).resolve()
    if directory.exists() and not directory.is_dir():
        raise ValueError(f"Run path is not a directory: {directory}")
    records, hashes, metadata, warnings = {}, {}, {}, []
    expected = {row["id"]: (index, row) for index, row in enumerate(rows)}
    for path in sorted(directory.rglob("*")) if directory.exists() else []:
        if path.is_symlink():
            raise ValueError(f"Symlink is not accepted as raw evidence: {path}")
        if path.is_file():
            hashes[str(path.relative_to(directory))] = {"bytes": path.stat().st_size, "sha256": digest(path)}
    for name in ("run_config.json", "environment.json", "model_info.json", "worker_status.json", "report.json", "progress.json"):
        path = directory / name
        metadata[name[:-5]] = read_json(path) if path.exists() else None
    config = metadata["run_config"]
    if config is not None:
        for field, value in (("dataset_sha256", DATASET_SHA256), ("runner_sha256", RUNNER_SHA256),
                             ("parser_version", PARSER_VERSION)):
            if config.get(field) != value:
                raise ValueError(f"Run configuration {field} mismatch: {directory}")
    else:
        warnings.append("Missing run configuration; cannot establish model/protocol provenance")
    identity = validate_model_identity(config, metadata["model_info"], expected_identity)
    warnings.extend(identity["unresolved_reasons"])
    selected = directory / "selected_dataset.jsonl"
    if selected.exists():
        selected_rows = [json.loads(line, object_pairs_hook=unique_keys) for line in selected.read_text(encoding="utf-8").splitlines()]
        if selected_rows != rows:
            raise ValueError(f"Run did not select the identical full 48-row panel: {directory}")
    else:
        warnings.append("Missing selected dataset copy")
    for path in sorted((directory / "examples").glob("*.json")):
        record = read_json(path)
        identifier = record.get("id")
        if identifier not in expected or identifier in records:
            raise ValueError(f"Extra or duplicate example id: {identifier!r}")
        index, row = expected[identifier]
        validate_record(record, row, index)
        records[identifier] = record
    return {"path": str(directory), "records": records, "file_hashes": hashes,
            "metadata": metadata, "warnings": warnings,
            "model": config.get("model") if config else directory.name,
            "revision": config.get("revision") if config else None,
            "identity_verification": identity,
            "provenance_available": config is not None and selected.exists() and identity["resolved"]}


def outcome(record, method):
    if record is None:
        return "missing", None
    if record.get("error") is not None:
        return "error", None
    if record.get("prompt_truncated") or record.get("prompt_over_limit"):
        return "truncated", None
    if method == "strict_generation":
        prediction = parse_label(record.get("decoded_output", ""))
    else:
        choice = record.get("choice_logits", {})
        if choice.get("status") != "supported":
            return "unsupported", None
        prediction = choice.get("prediction")
    return ("valid", prediction) if prediction in LABELS else ("invalid", None)


def counts(rows, records, method):
    result = {"denominator": len(rows), "correct": 0, "valid": 0, "invalid": 0,
              "error": 0, "missing": 0, "truncated": 0, "unsupported": 0}
    for row in rows:
        status, prediction = outcome(records.get(row["id"]), method)
        result[status] += 1
        result["correct"] += int(status == "valid" and prediction == row["reference"])
    result["incorrect_valid"] = result["valid"] - result["correct"]
    result["coverage"] = (len(rows) - result["missing"]) / len(rows)
    result["valid_output_coverage"] = result["valid"] / len(rows)
    result["correct_fraction_of_fixed_panel"] = result["correct"] / len(rows)
    result["complete_eligible_panel"] = not any(result[key] for key in ("error", "missing", "truncated", "unsupported"))
    return result


def percentile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def paired_comparison(rows, baseline, candidate, method, repetitions=REPETITIONS, seed=SEED):
    a, b = counts(rows, baseline["records"], method), counts(rows, candidate["records"], method)
    reasons = []
    for name, run, summary in (("baseline", baseline, a), ("candidate", candidate, b)):
        if not run["provenance_available"]:
            reasons.append(f"{name}: missing or unresolved model/protocol provenance")
        for key in ("error", "missing", "truncated", "unsupported"):
            if summary[key]:
                reasons.append(f"{name}: {summary[key]} {key} rows")
    result = {"method": method, "available": not reasons, "unavailable_reasons": reasons,
              "direction": "candidate_minus_baseline", "seed": seed, "bootstrap_repetitions": repetitions,
              "interval": "paired source-group cluster percentile 95%; all translations resampled together",
              "interpretation": "descriptive uncertainty on a tiny development panel, not evidence of a leaderboard win"}
    if reasons:
        return result
    groups = defaultdict(list)
    wins = {"both_correct": 0, "baseline_only_correct": 0, "candidate_only_correct": 0, "neither_correct": 0}
    for row in rows:
        pa = outcome(baseline["records"][row["id"]], method)[1]
        pb = outcome(candidate["records"][row["id"]], method)[1]
        ca, cb = pa == row["reference"], pb == row["reference"]
        groups[row["source_group_id"]].append(int(cb) - int(ca))
        wins["both_correct" if ca and cb else "baseline_only_correct" if ca else "candidate_only_correct" if cb else "neither_correct"] += 1
    grouped = list(groups.values())
    rng, draws = random.Random(seed), []
    for _ in range(repetitions):
        sampled = [rng.choice(grouped) for _ in grouped]
        draws.append(sum(sum(group) for group in sampled) / sum(map(len, sampled)))
    result.update(source_groups=len(grouped), paired_rows=len(rows), paired_counts=wins,
                  delta=(b["correct"] - a["correct"]) / len(rows),
                  ci95=[percentile(draws, .025), percentile(draws, .975)])
    return result


def numeric_summary(values):
    values = [value for value in values if isinstance(value, (float, int)) and not isinstance(value, bool)
              and math.isfinite(value) and value >= 0]
    if not values:
        return {"count": 0, "mean": None, "median": None, "p95": None, "min": None, "max": None}
    return {"count": len(values), "mean": statistics.mean(values), "median": statistics.median(values),
            "p95": percentile(values, .95), "min": min(values), "max": max(values)}


def timing_memory(records):
    eligible = [record for record in records.values() if outcome(record, "strict_generation")[0] == "valid"]
    forwards = [call for record in eligible for call in record.get("diagnostic_forward_timings", {}).get("forward_calls", [])
                if call.get("returned_output") is True]
    return {"eligibility": "completed, no execution error/truncation, valid generated A-D; correctness not required",
            "eligible_examples": len(eligible), "excluded_records": len(records) - len(eligible),
            "cold_first_generation_records": sum(bool(record.get("first_generation")) for record in eligible),
            "generate_total_seconds": numeric_summary([record.get("generate_total_seconds") for record in eligible]),
            "prefill_forward_seconds": numeric_summary([call.get("seconds") for call in forwards if call.get("phase") == "prefill"]),
            "single_token_decode_forward_seconds": numeric_summary([call.get("seconds") for call in forwards if call.get("phase") == "decode_single_token"]),
            "prompt_tokens": numeric_summary([record.get("prompt_tokens") for record in eligible]),
            "generated_tokens_including_special_tokens": numeric_summary([record.get("generated_tokens") for record in eligible]),
            "gpu_peak_allocated_bytes": numeric_summary([record.get("gpu_peak_allocated_bytes") for record in eligible]),
            "gpu_peak_reserved_bytes": numeric_summary([record.get("gpu_peak_reserved_bytes") for record in eligible]),
            "process_peak_rss_bytes": numeric_summary([record.get("process_peak_rss_bytes") for record in eligible]),
            "interpretation": "cold/no-warmup eager instrumented forwards; CUDA synchronizes each boundary; total generate includes prefill and generation; no serving, end-to-end TTFT or energy claim; RSS is process high-water, not request-only memory"}


def analyze(rows, baseline, candidate, evidence_root=None):
    result = {"schema": "nigeria-pilot-analysis-v1", "dataset_sha256": DATASET_SHA256,
              "expected_model_pins": MODEL_PINS,
              "rows": len(rows), "source_groups": len({row["source_group_id"] for row in rows}),
              "languages": sorted(LANGUAGES), "parser_version": PARSER_VERSION,
              "analyzer_sha256": digest(__file__), "models": {}, "paired": {}, "host_metadata": {}, "host_file_hashes": {}}
    for name, run in (("baseline", baseline), ("candidate", candidate)):
        entry = {key: value for key, value in run.items() if key != "records"}
        entry["methods"] = {method: {"overall": counts(rows, run["records"], method),
            "by_language": {language: counts([r for r in rows if r["language"] == language], run["records"], method)
                            for language in sorted(LANGUAGES)}} for method in METHODS}
        entry["timing_memory"] = timing_memory(run["records"])
        result["models"][name] = entry
    for method in METHODS:
        result["paired"][method] = paired_comparison(rows, baseline, candidate, method)
    if evidence_root:
        for name in ("JOB.json", "host_environment.json", "execution.json", "target_package_versions.json", "OUTPUT_MANIFEST.json"):
            path = Path(evidence_root) / name
            if path.exists():
                result["host_metadata"][name] = read_json(path)
                result["host_file_hashes"][name] = {"bytes": path.stat().st_size, "sha256": digest(path)}
    return result


def render_markdown(analysis):
    models = analysis["models"]
    lines = ["# AfriMMLU development pilot: recovered evidence", "",
             "This report describes a fixed 48-row development panel: 12 source questions, each represented in English, Hausa, Igbo and Yoruba. It does not establish a leaderboard win or general Nigerian-language superiority.", "",
             f"**Baseline:** {models['baseline']['model']}  ", f"**Candidate:** {models['candidate']['model']}", "",
             "All fixed-panel rows remain in denominators. Missing, failed, truncated or unsupported rows are visible. If coverage or method availability is incomplete, correct/fixed-panel fractions are conservative accounting, not a completed accuracy result.", ""]
    for method in METHODS:
        lines.extend(["## " + method.replace("_", " ").title(), "",
                      "Counts are baseline / candidate. Invalid generated responses count as incorrect; they are not omitted.", "",
                      "| Language | Correct / fixed denominator | Invalid | Errors | Missing | Unsupported | Truncated |",
                      "| --- | --- | --- | --- | --- | --- | --- |"])
        for language in analysis["languages"] + ["overall"]:
            entries = []
            for name in ("baseline", "candidate"):
                summary = models[name]["methods"][method]
                entries.append(summary["overall"] if language == "overall" else summary["by_language"][language])
            left, right = entries
            pair = lambda key: f"{left[key]} / {right[key]}"
            correct = f"{left['correct']}/{left['denominator']} · {right['correct']}/{right['denominator']}"
            lines.append(f"| {language} | {correct} | {pair('invalid')} | {pair('error')} | {pair('missing')} | {pair('unsupported')} | {pair('truncated')} |")
        comparison = analysis["paired"][method]
        if comparison["available"]:
            low, high = comparison["ci95"]
            lines.extend(["", f"Candidate minus baseline: **{comparison['delta'] * 100:+.2f} percentage points**; descriptive 95% cluster-bootstrap interval **[{low * 100:+.2f}, {high * 100:+.2f}] points**."])
        else:
            lines.extend(["", "Paired interval unavailable: " + "; ".join(comparison["unavailable_reasons"]) + "."])
        lines.extend(["", "The bootstrap uses 10,000 draws with seed 20261206, resampling entire source questions with all four translations together. Invalid generation outputs remain failures. Missing/error/truncated rows or unavailable choice scoring prevent the corresponding paired interval.", ""])
    lines.extend(["## Diagnostic timing and memory", "",
                  "Only completed records with a valid generated A–D label and no error/truncation enter this table; incorrect valid answers are included. These are cold/no-warmup eager, synchronized, instrumented measurements. Prefill and single-token decode entries time model forwards; total generation includes both. They are not production serving latency, end-to-end TTFT, or energy measurements.", "",
                  "| Model | Eligible rows | Prefill median ms | One-token decode-forward median ms | Total generate median ms | Max GPU allocated MiB |",
                  "| --- | --- | --- | --- | --- | --- |"])
    def value(number, multiplier=1):
        return "unavailable" if number is None else f"{number * multiplier:.3f}"
    for name in ("baseline", "candidate"):
        metrics = models[name]["timing_memory"]
        lines.append(f"| {name} | {metrics['eligible_examples']} | {value(metrics['prefill_forward_seconds']['median'], 1000)} | {value(metrics['single_token_decode_forward_seconds']['median'], 1000)} | {value(metrics['generate_total_seconds']['median'], 1000)} | {value(metrics['gpu_peak_allocated_bytes']['max'], 1 / 1048576)} |")
    lines.extend(["", "## Model and evidence provenance", "",
                  "| Model | Exact model revision | Reported logical parameters | Model footprint bytes | Quantization |",
                  "| --- | --- | --- | --- | --- |"])
    for name in ("baseline", "candidate"):
        entry = models[name]
        info = entry["metadata"].get("model_info") or {}
        lines.append(f"| {name} | {entry['revision'] or 'unavailable'} | {info.get('logical_parameter_count', 'unavailable')} | {info.get('model_memory_footprint_bytes', 'unavailable')} | {info.get('quantization', 'unavailable')} |")
    lines.extend(["", "Logical parameter counts and model footprint are the frozen runner's measurements; packed tensor-element counts, runtime packages, GPU details, raw input file hashes, complete configuration, parsing version and per-language coverage are retained in analysis.json.", "",
                  f"Dataset SHA256: `{analysis['dataset_sha256']}`  ", f"Analyzer SHA256: `{analysis['analyzer_sha256']}`", "",
                  "The 48 translated rows represent only 12 source questions. Intervals are descriptive for this tiny development panel and do not correct dataset selection, translation errors, pretraining contamination or multiple comparisons. Timing subsets can differ when one model produces more invalid outputs. No automatic promotion or winner declaration is made.", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=str(Path(__file__).with_name("pilot_dev.jsonl")))
    parser.add_argument("--baseline-dir", required=True)
    parser.add_argument("--candidate-dir", required=True)
    parser.add_argument("--evidence-root")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    try:
        output = Path(args.output_dir).resolve()
        if output.exists():
            raise ValueError("Output directory already exists; no overwriting")
        for source in (args.baseline_dir, args.candidate_dir):
            if output.is_relative_to(Path(source).resolve()):
                raise ValueError("Analysis output must be outside raw model-run directories")
        rows = load_panel(args.dataset)
        baseline = load_run(args.baseline_dir, rows, MODEL_PINS["baseline"])
        candidate = load_run(args.candidate_dir, rows, MODEL_PINS["candidate"])
        result = analyze(rows, baseline, candidate, args.evidence_root)
        output.mkdir(parents=True, exist_ok=False)
        (output / "analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        (output / "analysis.md").write_text(render_markdown(result), encoding="utf-8")
        print(json.dumps({"output_dir": str(output), "models": {name: result['models'][name]['methods'] for name in ('baseline', 'candidate')}, "paired": result["paired"]}, ensure_ascii=False))
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(2, f"Analysis failed: {exc}\n")


if __name__ == "__main__":
    main()
