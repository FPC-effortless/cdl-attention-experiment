"""Render saved diagnostic results only; never evaluates or fits a model.

Default reproduction command, from the repository root:
    python research/cog-exact-payload-transfer-023/make_figures.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np


ROOT = Path(__file__).resolve().parent
SEEDS = ("10007", "10009", "10037")
ARMS = (
    ("native", "Native COG", "#52687B"),
    ("matrix_no_query", "Skip query matrix write", "#52687B"),
    ("native_o4", "Native + O4", "#217A9C"),
    ("native_protected", "Native + protected O4", "#217A9C"),
    ("matrix_o4", "Skip query write + O4", "#217A9C"),
    ("matrix_protected", "Skip query write + protected O4", "#217A9C"),
    ("oracle_clean_payload", "Oracle: clean payload", "#8064A2"),
    ("oracle_no_unrelated", "Oracle: remove unrelated", "#8064A2"),
    ("attention", "Matched attention", "#2A8262"),
)
MARKERS = ("o", "^", "s")


def _style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#AAB2BA",
        "axes.labelcolor": "#253746",
        "text.color": "#253746",
        "xtick.color": "#52616B",
        "ytick.color": "#253746",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "svg.fonttype": "none",
        "svg.hashsalt": "cog-payload-transfer-023",
        "savefig.dpi": 220,
    })


def validation_rows(outcomes):
    rows = []
    for records in (8, 16):
        for arm, label, _ in ARMS:
            per_seed = []
            for seed in SEEDS:
                result = outcomes[seed]["validation"][str(records)]["arms"][arm]
                count, total = result["strict_complete"], result["families"]
                if result["views"] != 5 or total != 256 or not 0 <= count <= total:
                    raise ValueError("unexpected saved strict-five-view outcome")
                per_seed.append({"seed": seed, "correct": count, "families": total,
                                 "percent": 100.0 * count / total})
            correct = sum(row["correct"] for row in per_seed)
            families = sum(row["families"] for row in per_seed)
            rows.append({"records": records, "arm": arm, "label": label,
                         "correct": correct, "families": families,
                         "percent": 100.0 * correct / families, "per_seed": per_seed})
    return rows


def save_figure(fig, output, name):
    for suffix in ("png", "svg"):
        options = {"metadata": {"Date": None}} if suffix == "svg" else {}
        fig.savefig(output / f"{name}.{suffix}", facecolor="white", **options)
    plt.close(fig)


def plot_validation(rows, output):
    lookup = {(row["records"], row["arm"]): row for row in rows}
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 7.0), sharey=True)
    fig.subplots_adjust(left=0.285, right=0.985, bottom=0.29, top=0.79, wspace=0.18)
    for ax, records in zip(axes, (8, 16)):
        for i, (arm, _label, color) in enumerate(ARMS):
            row = lookup[records, arm]
            oracle = arm.startswith("oracle_")
            ax.barh(i, row["percent"], height=0.67,
                    color="#EEE8F4" if oracle else color,
                    edgecolor=color if oracle else "none",
                    hatch="////" if oracle else None, linewidth=0.8, zorder=2)
            for offset, marker, seed_row in zip((-0.16, 0.0, 0.16), MARKERS, row["per_seed"]):
                ax.scatter(seed_row["percent"], i + offset, s=22,
                           marker=marker, facecolor="white", edgecolor="#263440",
                           linewidth=0.8, zorder=4)
            ax.text(123.0, i, f'{row["percent"]:.1f}%', ha="right", va="center",
                    fontsize=10.2, weight="bold" if arm in ("native", "attention") else "normal")
        ax.set_xlim(0, 125)
        ax.set_xticks((0, 25, 50, 75, 100))
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.grid(axis="x", color="#E3E8ED", linewidth=0.7, zorder=0)
        ax.tick_params(axis="y", length=0, pad=10)
        ax.set_title(f"{records} records", loc="left", fontweight="bold", pad=15)
        ax.set_xlabel("Strict family accuracy", labelpad=8)
        ax.axhline(5.55, color="#C5CCD3", lw=0.7)
        ax.axhline(7.55, color="#C5CCD3", lw=0.7)
        ax.set_ylim(len(ARMS) - 0.45, -0.65)
    axes[0].set_yticks(range(len(ARMS)), [row[1] for row in ARMS])
    for label, (arm, _, _) in zip(axes[0].get_yticklabels(), ARMS):
        if arm.startswith("oracle_"):
            label.set_color("#715494")
        elif arm == "attention":
            label.set_color("#237254")
    fig.text(0.045, 0.945, "COG-021 payload-transfer diagnostic", fontsize=18, weight="bold")
    fig.text(0.045, 0.900, "Disjoint development validation · five counterfactual views · protected TEST unused",
             fontsize=11, color="#52616B")
    handles = [Line2D([], [], linestyle="none", marker=marker, markersize=5,
                      markerfacecolor="white", markeredgecolor="#263440", label=f"Seed {seed}")
               for seed, marker in zip(SEEDS, MARKERS)]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.99, 0.87),
               frameon=False, ncol=3, fontsize=9, handletextpad=0.45, columnspacing=1.3)
    fig.text(0.045, 0.135,
             "Bars show pooled success: 768 families per condition. Markers show three checkpoints, 256 families each.\n"
             "A successful family requires both ordered answers correct in all five views.",
             fontsize=9.5, linespacing=1.5, color="#52616B")
    fig.text(0.045, 0.055,
             "Hatched rows are offline oracle substitutions using gold provenance; they are not deployable repairs.\n"
             "O4 is a forward-only ridge correction of the readout. The protected variant constrains its local feature directions.",
             fontsize=9.5, linespacing=1.5, color="#52616B")
    save_figure(fig, output, "validation_summary")


def transfer_rows(summary):
    metrics = ("selected_norm", "unrelated_norm", "query_insertion_norm", "query_erasure_norm", "query_effect_norm")
    rows = []
    for records in (8, 16):
        candidates = [row for row in summary if row["panel"] == "validation"
                      and row["records"] == records and row["stratum"] == "all"]
        if len(candidates) != 1:
            raise ValueError("expected one pooled all-role validation transfer summary")
        record = candidates[0]
        for metric in metrics:
            value = record["metrics"][metric]
            if value["n"] != 7680:
                raise ValueError("expected 7,680 pooled validation role reads")
            rows.append({"records": records, "metric": metric,
                         "mean": value["mean"], "role_rows": value["n"]})
    return rows


def plot_transfer(rows, output):
    metrics = (
        ("selected_norm", "Selected\npayload"),
        ("unrelated_norm", "Unrelated\nwrites"),
        ("query_insertion_norm", "Query\ninsertion"),
        ("query_erasure_norm", "Query\nerasure"),
        ("query_effect_norm", "Net query\neffect"),
    )
    lookup = {(row["records"], row["metric"]): row for row in rows}
    fig, ax = plt.subplots(figsize=(10.4, 5.9))
    fig.subplots_adjust(left=0.09, right=0.975, top=0.76, bottom=0.27)
    x = np.arange(len(metrics))
    width = 0.34
    for offset, records, color in ((-width / 2, 8, "#95C7D7"), (width / 2, 16, "#217A9C")):
        values = [lookup[records, metric]["mean"] for metric, _ in metrics]
        bars = ax.bar(x + offset, values, width, color=color, label=f"{records} records", zorder=3)
        ax.bar_label(bars, labels=[f"{value:.3f}" for value in values], padding=5, fontsize=10)
    ax.set_xticks(x, [label for _, label in metrics])
    ax.set_ylim(0, 1.16)
    ax.set_yticks(np.arange(0, 1.01, 0.25))
    ax.set_ylabel("Mean contribution-vector L2 norm", labelpad=12)
    ax.tick_params(axis="x", length=0, pad=8)
    ax.grid(axis="y", color="#E3E8ED", linewidth=0.7, zorder=0)
    ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=10)
    fig.text(0.045, 0.94, "Unrelated payload contributions grow with record count", fontsize=17, weight="bold")
    fig.text(0.045, 0.892, "Exact transfer decomposition of frozen native COG · development validation only",
             fontsize=11, color="#52616B")
    fig.text(0.045, 0.145,
             "Pooled means over 7,680 role reads per record count: three checkpoints × 256 families × five views × two roles.\n"
             "The query effect includes both payload insertion and erasure of prior memory. Norms are not additive.",
             fontsize=9.5, linespacing=1.5, color="#52616B")
    fig.text(0.045, 0.063,
             "These magnitudes describe transport conditional on observed keys and gates, not probabilities or changes in answer accuracy.",
             fontsize=9.3, color="#52616B")
    save_figure(fig, output, "transfer_norms")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=ROOT / "evidence" / "run-20261206")
    parser.add_argument("--output", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    outcome_path = args.evidence / "OUTCOMES.json"
    transfer_path = args.evidence / "TRANSFER_SUMMARY.json"
    outcomes = json.loads(outcome_path.read_text())
    summary = json.loads(transfer_path.read_text())
    validation = validation_rows(outcomes)
    transfer = transfer_rows(summary)
    args.output.mkdir(parents=True, exist_ok=True)
    _style()
    plot_validation(validation, args.output)
    plot_transfer(transfer, args.output)
    receipt = {
        "schema": "cog_payload_transfer_023.figure_data.v1",
        "source_panel": "validation",
        "source_files": {str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path): hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in (outcome_path, transfer_path)},
        "strict_family_accuracy": validation,
        "contribution_norms": transfer,
        "new_model_evaluations": 0,
        "new_fits": 0,
    }
    (args.output / "FIGURE_DATA.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": "PASS", "figures": ["validation_summary", "transfer_norms"],
                      "formats": ["png", "svg"], "new_model_evaluations": 0, "new_fits": 0}))


if __name__ == "__main__":
    main()
