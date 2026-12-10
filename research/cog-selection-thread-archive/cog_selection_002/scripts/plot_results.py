#!/usr/bin/env python3
"""Render the already-computed static selection summary; no model fitting.

The three regret panels show best available outcomes within each shortlist.
They do not imply that one model simultaneously achieves all three outcomes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, StrMethodFormatter


POLICIES = (
    ("random_top1", "Random  ·  k=1", "#9AA5B3"),
    ("ridge_top1", "Ridge  ·  k=1", "#326BAA"),
    ("random_top2", "Random  ·  k=2", "#9AA5B3"),
    ("ridge_top2", "Ridge  ·  k=2", "#326BAA"),
    ("diverse_top2", "Diverse ridge  ·  k=2", "#C47B28"),
)


def render(source: Path, output: Path) -> None:
    data = json.loads(source.read_text(encoding="utf-8"))
    replay = data["language_frozen_shortlists"]
    summary = replay["summary"]
    if replay["selection_target"] != "language_bpb_only":
        raise ValueError("Figure requires language-frozen shortlists.")
    if replay["folds_are_independent"]:
        raise ValueError("Figure caveat requires the overlapping-pool replay.")
    if data["joint_memory_gate"]["memory_gate_pass_count"] != 0:
        raise ValueError("Update the competence caption for changed results.")
    if not all(data["joint_memory_gate"]["paired_metrics_all_zero"].values()):
        raise ValueError("Update the all-zero paired-outcomes caption.")
    for name, _, _ in POLICIES:
        expected_k = int(name[-1])
        if summary[name]["shortlist_size"] != expected_k:
            raise ValueError(f"Unexpected shortlist size: {name}")

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 13,
            "axes.titlesize": 15,
            "axes.titleweight": "bold",
            "axes.labelsize": 12,
            "axes.edgecolor": "#CBD1D8",
            "axes.labelcolor": "#475569",
            "text.color": "#172B4D",
            "xtick.color": "#475569",
            "ytick.color": "#172B4D",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=180)
    fig.subplots_adjust(left=0.18, right=0.955, bottom=0.225, top=0.825,
                        wspace=0.70, hspace=0.48)
    y = [0, 1, 2.4, 3.4, 4.4]
    labels = [label for _, label, _ in POLICIES]
    colors = [color for _, _, color in POLICIES]

    panels = (
        ("A", "Language regret", "language_bpb", "BPB · lower is better"),
        ("B", "Eight-key long-context regret", "eight_long", "Score fraction · lower is better"),
        ("C", "Reset regret", "reset", "Score fraction · lower is better"),
        ("D", "BB retention when present", None, "Probability · higher preserves more coverage"),
    )

    for ax, (letter, title, metric, xlabel) in zip(axes.flat, panels):
        if metric is None:
            values = [
                summary[name]["temporal_classes"]["BB"]
                ["probability_class_retained_given_present"]
                for name, _, _ in POLICIES
            ]
            x_max = 1.075
            value_text = [f"{100 * value:.1f}%" for value in values]
            ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
            ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        else:
            values = [
                summary[name]["metrics"][metric]["best_available_regret"]
                for name, _, _ in POLICIES
            ]
            x_max = max(values) * 1.28
            precision = 6 if metric == "language_bpb" else 4
            value_text = [f"{value:.{precision}f}" for value in values]
            ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.3f}"))

        bars = ax.barh(y, values, color=colors, height=0.62, zorder=3)
        for bar, text in zip(bars, value_text):
            ax.text(bar.get_width() + x_max * 0.025,
                    bar.get_y() + bar.get_height() / 2,
                    text, va="center", ha="left", fontsize=12, color="#172B4D")
        ax.set_yticks(y, labels)
        ax.tick_params(axis="y", length=0, pad=8, labelsize=12)
        ax.tick_params(axis="x", length=3, labelsize=10)
        ax.set_ylim(4.95, -0.65)
        ax.set_xlim(0, x_max)
        ax.axhline(1.7, color="#CFD6DE", lw=1, linestyle=(0, (3, 3)), zorder=1)
        ax.set_title(f"{letter}   {title}", loc="left", pad=12)
        ax.set_xlabel(xlabel, labelpad=8)
        ax.grid(axis="x", color="#E6EAF0", linewidth=0.7, zorder=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)

    fig.text(0.055, 0.952, "COG experiment-selection trade-offs",
             ha="left", va="top", fontsize=25, fontweight="bold")
    fig.text(0.055, 0.909,
             "Language-ranked shortlists from SEARCH-002 · retrospective development replay",
             ha="left", va="top", fontsize=15, color="#475569")
    fig.text(0.055, 0.874,
             "Ridge improves language selection; memory diagnostics and mechanism coverage can worsen.",
             ha="left", va="top", fontsize=14, color="#475569")

    counts = data["inventory"]
    n_config = counts["primary_configurations"]
    n_seed = len(counts["required_seeds"])
    n_pools = replay["fold_count"]
    bb_present = summary["ridge_top1"]["temporal_classes"]["BB"]["pool_count_present"]
    footer_lines = [
        "Regret = best available outcome within a shortlist versus its pool optimum. Best survivors can differ by metric.",
        "k is shortlist size: k=1 and k=2 require different budgets. BB coverage is a mechanism measure, not competence.",
        f"{n_pools} overlapping three-candidate pools · {n_config} configurations × {n_seed} seeds · BB present in {bb_present} pools. No independent-pool error bars.",
        "All four-key paired, eight-key paired and revision scores are zero; no configuration passes the memory gates.",
    ]
    for pos, line in zip([0.143, 0.113, 0.083, 0.053], footer_lines):
        fig.text(0.055, pos, line, ha="left", va="top", fontsize=12, color="#475569")

    output.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    fig.savefig(output, dpi=180, metadata={
        "Title": "COG experiment-selection trade-offs",
        "Description": "Source: results/static_results.json; SHA256=" + digest,
        "Software": "Matplotlib; scripts/plot_results.py",
    })
    plt.close(fig)
    print(json.dumps({"figure": str(output), "source": str(source),
                      "source_sha256": digest, "pixels": [2520, 1800]}))


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=root / "results/static_results.json")
    parser.add_argument("--output", type=Path,
                        default=root / "figures/COG_Selection_Tradeoffs.png")
    args = parser.parse_args()
    render(args.source, args.output)


if __name__ == "__main__":
    main()
