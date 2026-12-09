"""Render the reconstructed retrospective results without new statistical claims."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

METHODS = ("ridge", "nearest_neighbor", "smallest_parameter_count", "uniform_random_exact")
LABELS = ("Ridge (alpha = 10)", "Nearest neighbor", "Smallest parameter count", "Uniform random, exact")
COLORS = ("#087F8C", "#5677AF", "#BA7B22", "#84909A")
VARIABLES = ("language_bpb", "eight_long", "reset")
CONSTANTS = ("four_paired", "eight_paired", "revision")
FIELDS = ("analysis", "metric", "metric_unit", "original_metric_direction", "method", "status",
          "mean_selection_regret", "comparison_count", "comparison_unit", "comparison_dependence",
          "configuration_count", "seeds_per_configuration", "prefix_seconds", "endpoint_seconds",
          "shortlist_size", "winner_retained_seed_count", "constant_target_value",
          "prospective_compute_savings_measured", "source_file", "source_sha256", "caveat")


def read_result(path):
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def validate(selector, continuation):
    if selector["accounting"]["primary_configurations"] != 12:
        raise ValueError("Figure is scoped to twelve SEARCH-002 configurations")
    for metric in VARIABLES:
        result = selector["metrics"][metric]
        expected_unit = "bits_per_byte" if metric == "language_bpb" else "fraction"
        if result["unit"] != expected_unit or result["fold_count"] != 220 or result["folds_are_independent"] is not False:
            raise ValueError("Metric units or dependent-pool count changed")
        for method in METHODS:
            value = result["summary"][method]["mean_regret"]
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError("Invalid selection regret")
    for metric in CONSTANTS:
        result = selector["metrics"][metric]
        if result["status"] != "constant_target_no_discrimination" or result["constant_value"] != 0:
            raise ValueError("Constant-zero annotation is no longer valid")
    if continuation["cohort"]["fits"] != 15 or continuation["cohort"]["paired_seeds"] != [17, 29, 43]:
        raise ValueError("Wrong continuation cohort")
    for row in continuation["descriptive_summaries"]:
        if row["nominal_schedule"]["prospectively_executed"] is not False:
            raise ValueError("Figure must not imply a prospective cost result")


def csv_rows(selector, continuation, selector_sha, continuation_sha):
    rows = []
    common = {
        "analysis": "reconstructed_pre_run_retrospective", "comparison_count": 220,
        "comparison_unit": "heldout_configuration_trio", "comparison_dependence": "overlapping_not_independent",
        "configuration_count": 12, "seeds_per_configuration": 3,
        "prospective_compute_savings_measured": "false", "source_file": "selector_results.json",
        "source_sha256": selector_sha,
        "caveat": "Descriptive averages over 220 overlapping pools with three seeds averaged per configuration; no independent-fold interval or prospective saving.",
    }
    for name in VARIABLES:
        result = selector["metrics"][name]
        for method in METHODS:
            rows.append({**common, "metric": name, "metric_unit": result["unit"],
                         "original_metric_direction": result["direction"], "method": method,
                         "status": result["status"], "mean_selection_regret": result["summary"][method]["mean_regret"]})
    for name in CONSTANTS:
        result = selector["metrics"][name]
        rows.append({**common, "metric": name, "metric_unit": result["unit"],
                     "original_metric_direction": result["direction"], "method": "not_applicable",
                     "status": result["status"], "comparison_count": 0, "comparison_unit": "none_constant_target",
                     "mean_selection_regret": "", "constant_target_value": 0,
                     "caveat": "All twelve targets are zero; blank regret is intentional and does not claim successful selection."})
    for result in continuation["descriptive_summaries"]:
        item = {
            "analysis": "reconstructed_fixed_rule_continuation_retrospective", "metric": "language_bpb_60s",
            "metric_unit": "bits_per_byte", "original_metric_direction": "minimize",
            "status": "retrospective_descriptive_only", "comparison_count": 3,
            "comparison_unit": "paired_training_seed", "comparison_dependence": "same_seed_blocks_reused_across_prefixes_and_k",
            "configuration_count": 5, "seeds_per_configuration": 3,
            "prefix_seconds": result["prefix_seconds"], "endpoint_seconds": 60,
            "shortlist_size": result["shortlist_size"], "prospective_compute_savings_measured": "false",
            "source_file": "continuation_results.json", "source_sha256": continuation_sha,
            "caveat": "Three paired seeds, fixed unlearned rule and completed 60-second pilot only; no measured savings or adequately trained capability claim.",
        }
        rows.extend([
            {**item, "method": "prefix_bpb_top_k", "mean_selection_regret": result["mean_shortlist_regret_bpb"],
             "winner_retained_seed_count": result["seeds_retaining_an_endpoint_winner"]},
            {**item, "method": "uniform_random_exact", "mean_selection_regret": result["mean_exact_random_regret_bpb"]},
            {**item, "method": "endpoint_oracle", "mean_selection_regret": 0.0,
             "caveat": "Hindsight comparator requiring terminal labels; not a feasible prefix selector."},
        ])
    return rows


def render(selector, continuation, hashes, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                         "axes.edgecolor": "#B9C3CB", "text.color": "#24313B", "axes.labelcolor": "#35434D",
                         "xtick.color": "#53636F", "ytick.color": "#35434D"})
    fig = plt.figure(figsize=(14, 8.7), facecolor="white")
    fig.text(0.055, 0.955, "Retrospective selection results", fontsize=21, weight="bold")
    fig.text(0.055, 0.913, "COG-SURROGATE-001 reconstruction: 12 configurations × 3 seeds; train on 9, select among 3 held out.", fontsize=11.4)
    fig.text(0.055, 0.882, "220 overlapping pools are not independent. Descriptive means; no confidence intervals. Lower regret is better.", fontsize=10.5, color="#5A6872")
    for index, (name, title) in enumerate(zip(VARIABLES, ("A  Language", "B  Long-context diagnostic", "C  Reset diagnostic"))):
        ax = fig.add_axes([(0.235, 0.505, 0.775)[index], 0.445, 0.20, 0.35])
        values = [selector["metrics"][name]["summary"][method]["mean_regret"] for method in METHODS]
        ax.barh(range(4), values, color=COLORS, height=0.55, zorder=3)
        ax.set_ylim(3.7, -0.7)
        ax.set_yticks(range(4), LABELS if index == 0 else [""] * 4)
        ax.tick_params(axis="y", length=0, pad=10)
        ax.grid(axis="x", color="#E5EBEF", linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        xmax = max(values) * 1.32
        ax.set_xlim(0, xmax)
        ax.set_xlabel("Mean selection regret (BPB)" if index == 0 else "Mean selection regret (fraction)", fontsize=10, labelpad=10)
        ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=16)
        ax.locator_params(axis="x", nbins=4)
        for y, value in enumerate(values):
            ax.text(value + xmax * 0.025, y, f"{value:.4f}", va="center", fontsize=10.5)
    for left, width in [(0.055, 0.415), (0.505, 0.47)]:
        fig.add_artist(Rectangle((left, 0.095), width, 0.265, transform=fig.transFigure,
                                 facecolor="#F3F6F8", edgecolor="#D8E1E7", linewidth=0.8))
    fig.text(0.074, 0.319, "Three targets provide no discrimination", fontsize=12, weight="bold")
    fig.text(0.074, 0.276, "Four-paired, eight-paired and revision scores\nare zero for all 12 configurations.\n\nZero regret on these targets would not\nshow successful selection or task competence.", fontsize=11, linespacing=1.45, va="top")
    summaries = {r["shortlist_size"]: r for r in continuation["descriptive_summaries"] if r["prefix_seconds"] == 15.0}
    expected = {1: ["transformer"], 2: ["transformer", "native"]}
    for row in continuation["per_seed"]:
        if row["prefix_seconds"] == 15 and row["selected_by_prefix"] != expected[row["shortlist_size"]]:
            raise ValueError("Update continuation text for changed choices")
    fig.text(0.524, 0.319, "Separate continuation check: 15s → 60s", fontsize=12, weight="bold")
    fig.text(0.524, 0.278, "Fixed prefix-loss rule; no learned surrogate; 3 paired seeds.", fontsize=10.7)
    fig.text(0.524, 0.240,
             f"Keep 1: A0                  Winner retained {summaries[1]['seeds_retaining_an_endpoint_winner']}/3; regret {summaries[1]['mean_shortlist_regret_bpb']:.4f} BPB\n"
             f"Keep 2: A0 + Native    Winner retained {summaries[2]['seeds_retaining_an_endpoint_winner']}/3; regret {summaries[2]['mean_shortlist_regret_bpb']:.4f} BPB",
             fontsize=10.7, linespacing=1.65, va="top")
    fig.text(0.524, 0.142, "Retrospective 60-second pilot; no historical compute saving.\nTotal runtime savings and trained capability remain unmeasured.", fontsize=10.1, linespacing=1.5, va="top", color="#53636F")
    fig.text(0.055, 0.038, "Source hashes and exact values are in selection_summary.csv. These are newly reconstructed outputs, not recovered original analysis bytes.", fontsize=9.2, color="#667580")
    fig.savefig(path, dpi=180, facecolor="white", metadata={"Software": "COG-SURROGATE-001 reconstructed matplotlib summary", "Description": hashes})
    plt.close(fig)


def main():
    evidence = Path(__file__).resolve().parent / "evidence"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selector", type=Path, default=evidence / "selector_results.json")
    parser.add_argument("--continuation", type=Path, default=evidence / "continuation_results.json")
    parser.add_argument("--output-dir", type=Path, default=evidence)
    args = parser.parse_args()
    selector, selector_sha = read_result(args.selector)
    continuation, continuation_sha = read_result(args.continuation)
    validate(selector, continuation)
    rows = csv_rows(selector, continuation, selector_sha, continuation_sha)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "selection_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: format(value, ".17g") if isinstance(value, float) else value for key, value in row.items()})
    render(selector, continuation, f"selector_sha256={selector_sha}; continuation_sha256={continuation_sha}", args.output_dir / "results_overview.png")
    print(json.dumps({"rows": len(rows), "output_directory": str(args.output_dir), "selector_sha256": selector_sha, "continuation_sha256": continuation_sha}))


if __name__ == "__main__":
    main()
