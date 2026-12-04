"""Render a complete, validated COG-021 matrix without choosing favorable seeds."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics

from analyze import FAMILIES, FRACTIONS, SEEDS, load_results, summarize


def measured_profiles(results):
    rows = []
    expected = {(records, batch) for records in (8, 16) for batch in (1, 32)}
    for (family, fraction, seed), result in sorted(results.items()):
        profiles = result["timing"]["rows"]
        if len(profiles) != 4 or {(p["records"], p["batch_size"]) for p in profiles} != expected:
            raise ValueError("Inference profile dimensions differ from the frozen study")
        for profile in profiles:
            if profile.get("restore_logits_exact") is not True or profile.get("repetitions") != 15:
                raise ValueError("Full inference profile or restored-logit check missing")
            row = {"family": family, "label_fraction": fraction, "seed": seed,
                   "records": profile["records"], "batch_size": profile["batch_size"]}
            for field in ("prefill_ms", "query_answer_ms", "whole_request_ms"):
                values = profile["raw_ms"][field]
                if len(values) != 15 or any(not math.isfinite(x) or x <= 0 for x in values):
                    raise ValueError("Invalid warm model timing samples")
                median = statistics.median(values)
                if not math.isclose(median, profile["medians"][field], rel_tol=1e-12):
                    raise ValueError("Declared timing median differs from raw samples")
                row[field] = median
            for field in ("save_ms", "restore_ms"):
                values = profile[field]
                if len(values) != 3 or any(not math.isfinite(x) or x <= 0 for x in values):
                    raise ValueError("Invalid persistence timing samples")
                row[field] = statistics.median(values)
            for field in ("logical_bytes", "backing_bytes", "serialized_bytes"):
                value = profile[field]
                if type(value) is not int or value < 1:
                    raise ValueError("Invalid state-size measurement")
                row[field] = value
            rows.append(row)
    return rows


def render(results, summary, profiles):
    lines = ["# COG-QUERY-SUPERVISION-021: complete matrix", "",
             "All 36 terminal fit receipts passed matrix, exposure, pairing, checkpoint-hash and outcome-consistency checks. "
             "This table is a bounded synthetic query-decomposition result; independent result review remains a separate record.", "",
             "Each cell below is the mean percentage of complete counterfactual families across all three seeds. "
             "A complete family requires both ordered answers correct in every one of its five views. "
             "Each seed contributes 256 families per panel.", "",
             "## Accuracy across all panels", "",
             "| Family | Labels | 8 seen | 8 pairs | 8 layouts | 8 joint | 16 seen | 16 pairs | 16 layouts | 16 joint | Near gate, all seeds |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    panels = [f"{n}_{p}" for n in (8, 16) for p in
              ("test_seen", "test_held_pairs", "test_held_layouts", "test_joint")]
    for row in summary["table"]:
        values = [f"{100 * row['panels'][p]['mean_fraction']:.2f}%" for p in panels]
        lines.append("| " + " | ".join([row["family"], f"{100 * row['label_fraction']:g}%", *values,
                                       "PASS" if row["near_gate_all_seeds"] else "FAIL"]) + " |")
    lines += ["", "The near competence gate requires at least 251/256 complete families in each seed. "
              "A numerical lead over a reference that fails competence does not establish architectural superiority.", "",
              "## Every seed", "",
              "| Family | Labels | Seed | " + " | ".join(panels) + " |",
              "|---|---:|---:|" + "---:|" * len(panels)]
    for family in FAMILIES:
        for fraction in FRACTIONS:
            for seed in SEEDS:
                row = results[(family, fraction, seed)]
                counts = [str(row["evaluation"][p]["complete_families"]) + "/256" for p in panels]
                lines.append("| " + " | ".join([family, f"{fraction * 100:g}%", str(seed), *counts]) + " |")
    lines += ["", "## Training and warm request cost", "",
              "Training wall time is the mean per fit across three seeds and includes the training loop and its data handling. Inference values are "
              "means across the three seed-specific medians, at eight records and batch one. "
              "They exclude data generation and auxiliary support-head evaluation; they are compound-query timings, not token decoding.", "",
              "| Family | Labels | Total parameters | Inference-active parameters | Mean training wall seconds per fit | Prefill ms | Cached query/answer ms | Whole request ms | State backing bytes |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for family in FAMILIES:
        for fraction in FRACTIONS:
            fits = [results[(family, fraction, seed)] for seed in SEEDS]
            timings = [p for p in profiles if p["family"] == family and p["label_fraction"] == fraction
                       and p["records"] == 8 and p["batch_size"] == 1]
            for field in ("parameters", "inference_active_parameters"):
                if len({r[field] for r in fits}) != 1:
                    raise ValueError("Architecture parameter count changed across paired seeds")
            if len({p["backing_bytes"] for p in timings}) != 1:
                raise ValueError("State shape changed across paired seeds")
            values = [family, f"{fraction * 100:g}%", str(fits[0]["parameters"]),
                      str(fits[0]["inference_active_parameters"]),
                      f"{statistics.mean(r['training_wall_seconds'] for r in fits):.3f}"]
            values += [f"{statistics.mean(p[field] for p in timings):.5f}"
                       for field in ("prefill_ms", "query_answer_ms", "whole_request_ms")]
            values += [str(timings[0]["backing_bytes"])]
            lines.append("| " + " | ".join(values) + " |")
    lines += ["", "All 8/16-record and batch-1/32 profiles, serialization sizes, save and restore measurements "
              "are retained in `MEASUREMENTS.csv`; raw timing samples remain in each fit receipt.", "",
              "## Supervision differences", "",
              "The following COG contrasts use paired seeds and base families. Values are percentage-point differences "
              "with exploratory 95% hierarchical bootstrap intervals; the three seeds and multiple comparisons limit inference.", "",
              "| Labels | Reference labels | Panel | Difference (percentage points) | 95% interval |",
              "|---:|---:|---|---:|---|"]
    for row in summary["paired_supervision_comparisons"]:
        if row["family"] != "cog":
            continue
        low, high = row["interval_95"]
        lines.append(f"| {100 * row['label_fraction']:g}% | {100 * row['reference_label_fraction']:g}% | "
                     f"{row['panel']} | {100 * row['mean_difference']:+.2f} | [{100 * low:+.2f}, {100 * high:+.2f}] |")
    lines += ["", "`SUMMARY.json` retains every within-family supervision contrast and every matched "
              "COG-versus-delta/GRU/attention contrast on all eight panels. No favorable seed or panel is selected for the summary.", "",
              "## Limits", "",
              "Prefixes are packed records, and all query tokens occur during training. These results do not measure "
              "general language modeling, novel-alphabet parsing, hardware energy, or full Mamba/BDH comparisons. "
              "Total trainable capacity is matched; GRU includes 1,584 auxiliary-only parameters. "
              "The trainer's restored replay checks complete/base outcome arrays and counters; the persistence benchmark "
              "separately verifies exact continuation logits on its measurement batches. Independent full checkpoint "
              "reevaluation and remote archive custody must be assessed in their own receipts.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError("Refusing to overwrite a prior result report")
    results = load_results(args.roots)
    profiles = measured_profiles(results)
    summary = summarize(results)
    document = render(results, summary, profiles)
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "SUMMARY.json").write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n")
    (args.output_dir / "RESULTS.md").write_text(document)
    with (args.output_dir / "MEASUREMENTS.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(profiles[0]))
        writer.writeheader()
        writer.writerows(profiles)
    print(json.dumps({"complete_fits": len(results), "profile_rows": len(profiles),
                      "output_dir": str(args.output_dir)}))


if __name__ == "__main__":
    main()
