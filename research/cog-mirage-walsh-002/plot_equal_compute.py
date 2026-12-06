"""Render the completed equal-training-time pilot without estimating future data.

Example:
    python plot_equal_compute.py evidence/gpu_equal_time.json --out-dir evidence

Input is the raw receipt's ``results`` list, a JSON list of results, or a directory
of final.json files. All 15 fits must pass analyze_equal_compute.summarize before
any output is created. Only NumPy and Matplotlib beyond the standard library are
used; rendering uses the CPU Agg backend and never loads/trains a model.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import time

from analyze_equal_compute import ARMS, BUDGETS, SEEDS, summarize


LABELS = {"native": "Native COG HH", "walsh": "COG-Walsh", "band": "COG-Band",
          "dense_small": "COG-Dense-Small", "transformer": "Transformer A0"}
COLORS = {"native": "#222222", "walsh": "#0072B2", "band": "#D55E00",
          "dense_small": "#009E73", "transformer": "#CC79A7"}
MARKERS = {"native": "o", "walsh": "s", "band": "^", "dense_small": "D", "transformer": "v"}


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load(receipt):
    plans, source = {}, {}
    if isinstance(receipt, (str, Path)):
        path = Path(receipt)
        if path.is_dir():
            files = sorted(path.rglob("final.json"))
            if not files:
                files = sorted(path.rglob("result.json"))
            payload = []
            source = {"input_kind": "fit_directory", "files": []}
            for file in files:
                row = json.loads(file.read_text())
                payload.append(row)
                source["files"].append({"path": str(file.relative_to(path)), "sha256": _sha(file)})
                sample = file.parent / row["sampler"]["sample_file"]
                if sample.is_file():
                    plans[(row["arm"], row["seed"])] = sample
        else:
            payload = json.loads(path.read_text())
            source = {"input_kind": "raw_json", "filename": path.name, "sha256": _sha(path)}
    else:
        payload = receipt
        source = {"input_kind": "in_memory", "canonical_sha256": hashlib.sha256(_canonical(receipt).encode()).hexdigest()}
    records = payload if isinstance(payload, list) else payload.get("results")
    if not isinstance(records, list):
        raise ValueError("Expected a raw results list or a receipt with a results list")
    return records, plans, source


def _table(headers, rows):
    def cell(value):
        return str(value).replace("|", "\\|").replace("\n", " ")
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"] +
                     ["| " + " | ".join(cell(x) for x in row) + " |" for row in rows])


def _interval(stats):
    low, high = stats["descriptive_t95_interval"]
    return f'{stats["mean"]:+.5f} [{low:+.5f}, {high:+.5f}]'


def _attainment(row):
    if row["right_censored"]:
        return f'Right-censored at {row["censor_at_seconds"]:.3f} s'
    if row["first_observed_seconds"] == 0:
        return "At initialization (0 s)"
    low, high = row["observation_bracket_seconds"]
    suffix = "; final score regressed above threshold" if not row["qualifies_at_final_observation"] else ""
    return f'{low:.3f}–{high:.3f} s; first observed at {high:.3f} s{suffix}'


def _report(records, analysis, source, prefix):
    keyed = {(r["arm"], r["seed"]): r for r in records}
    grouped = {(r["arm"], r["budget_seconds"]): r for r in analysis["by_budget"]}
    means = []
    for arm in ARMS:
        cells = []
        for budget in BUDGETS:
            value = grouped[(arm, budget)]["validation_bpb"]
            cells.append(f'{value["mean"]:.5f} ± {value["sample_sd"]:.5f}')
        final = grouped[(arm, 60.0)]
        means.append([LABELS[arm], *cells, f'{final["actual_training_seconds"]["mean"]:.3f}',
                      f'{final["target_presentations"]["mean"] / 1e6:.3f}'])
    initial = [[LABELS[arm], seed, f'{keyed[(arm, seed)]["initial_validation"]["bpb"]:.6f}']
               for arm in ARMS for seed in SEEDS]
    observations = []
    for arm in ARMS:
        for seed in SEEDS:
            for row in sorted(keyed[(arm, seed)]["observations"], key=lambda x: x["budget_seconds"]):
                observations.append([LABELS[arm], seed, f'{row["budget_seconds"]:g}',
                                     f'{row["training_seconds"]:.6f}', row["step"], row["targets"],
                                     f'{row["validation"]["bpb"]:.6f}', f'{row["overshoot_seconds"]:.6f}'])
    contrasts = {(r["candidate"], r["reference"], r["budget_seconds"]): r for r in analysis["paired_contrasts"]}
    gap_means, gap_seeds = [], []
    for row in analysis["paired_gap_trajectories"]:
        candidate, reference = row["candidate"], row["reference"]
        label = f'{LABELS[candidate]} minus {LABELS[reference]}'
        gap_means.append([label, *[_interval(contrasts[(candidate, reference, b)]["absolute_bpb_difference"]) for b in BUDGETS],
                          _interval(row["paired_gap_change_60_minus_15"])])
        for seed_row in row["per_seed"]:
            values = seed_row["absolute_bpb_gaps"]
            gap_seeds.append([label, seed_row["seed"], *[f'{v:+.6f}' for v in values], f'{values[-1] - values[0]:+.6f}'])
    thresholds = {(r["arm"], r["seed"], r["threshold_bpb"]): r for r in analysis["time_to_quality"]}
    threshold_rows = [[LABELS[arm], seed, *[_attainment(thresholds[(arm, seed, threshold)]) for threshold in (3.0, 2.8)]]
                      for arm in ARMS for seed in SEEDS]
    return "\n\n".join([
        "# COG equal-training-time pilot",
        "Five primary arms, three paired seeds (17, 29, 43), and one fresh 60-second schedule per fit. "
        "Validation uses the full development byte stream. This is synchronized training wall time on the recorded hardware, "
        "not equal FLOPs, energy or total lifecycle time. All 15 completed fits and all declared checkpoints are included.",
        f'![Measured loss and exposure]({prefix}.png)',
        "**Figure:** Left: validation BPB at the nominal 15/30/60-second boundaries, mean ± sample standard deviation across "
        "three seeds. Right: measured target-byte presentations against actual accumulated training time, including "
        "the crossing-update overshoot; error bars show mean ± sample SD in both coordinates. Faint dots show individual seeds. "
        "Lines connect observations only and do not estimate intermediate or future performance. The loss axis shows all "
        "three post-training checkpoints and their error bars; initialization is omitted from that panel and retained in full below.",
        "## Means across seeds",
        _table(["Arm", "15 s BPB ± SD", "30 s BPB ± SD", "60 s BPB ± SD", "Final actual seconds, mean", "Final targets, mean (M)"], means),
        "## Initialization: every seed at 0 seconds",
        _table(["Arm", "Seed", "Initial validation BPB"], initial),
        "## Every measured checkpoint",
        _table(["Arm", "Seed", "Nominal s", "Actual s", "Updates", "Target bytes presented", "Validation BPB", "Overshoot s"], observations),
        "## Paired gap trajectories",
        "Each gap is candidate BPB minus reference BPB for the same seed and nominal time. Negative favors the candidate. "
        "A negative 60-minus-15-second change means the gap moved toward the candidate; it is not, by itself, proof of catching up. "
        "Brackets are descriptive 95% paired t intervals with two degrees of freedom. Three seeds and multiple comparisons "
        "limit their interpretation; these are not sample-SD bars from the figure.",
        _table(["Contrast", "15 s gap [t95]", "30 s gap [t95]", "60 s gap [t95]", "Gap change, 60−15 s [t95]"], gap_means),
        "### Paired gaps for every seed",
        _table(["Contrast", "Seed", "15 s ΔBPB", "30 s ΔBPB", "60 s ΔBPB", "60−15 s change"], gap_seeds),
        "## Predeclared time-to-quality observations",
        "These are first-observed endpoint brackets, with right-censoring when no endpoint qualifies. "
        "Loss may cross and regress between observations; the bracket does not establish the first continuous-time "
        "crossing, and right-censoring does not exclude an earlier unobserved excursion. No interpolation is used.",
        _table(["Arm", "Seed", "3.0 BPB threshold", "2.8 BPB threshold"], threshold_rows),
        "## Provenance and checks",
        "The analyzer requires every fit, validates configuration/clock/overshoot and available run/corpus identities, "
        "regenerates the paired sampling streams, and checks every recorded prefix digest. Actual sample arrays are also "
        "checked when supplied. Receipt and sample consistency are distinct from independent checkpoint inference replay.",
        "```json\n" + json.dumps({"input": source, "provenance_checks": analysis["provenance_checks"],
                                      "corpus_manifest_identity_checked": analysis["paired_sampler_checks"]["corpus_manifest_identity_checked"],
                                      "sample_verification_methods": sorted({r["method"] for r in analysis["paired_sampler_checks"]["methods"]}),
                                      "sources": records[0].get("sources"), "environment": records[0].get("environment"),
                                      "dataset": records[0].get("dataset")}, indent=2) + "\n```",
        "## Scope of the evidence",
        "This finite pilot measures development loss and exposure under one implementation and training recipe. "
        "It does not establish intelligence retention, a general architecture ranking, optimized-kernel potential or "
        "asymptotic learning behavior. Training warmup, evaluation, checkpointing, export and other lifecycle costs "
        "are separate from the plotted training clock and remain in the raw receipts.",
    ]) + "\n"


def render_report(receipt, output_dir=None, *, prefix="gpu_equal_time", sample_plans=None):
    """Validate raw results, then write PNG/SVG, Markdown, CSV and JSON artifacts."""
    start = time.perf_counter()
    records, loaded_plans, source = _load(receipt)
    if sample_plans:
        loaded_plans.update(sample_plans)
    analysis = summarize(records, sample_plans=loaded_plans)
    if not prefix or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in prefix):
        raise ValueError("Output prefix must contain only letters, digits, hyphens or underscores")
    output = Path(output_dir) if output_dir is not None else Path(__file__).resolve().parent / "evidence"

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "svg.fonttype": "none", "svg.hashsalt": "cog-equal-time001"})
    figure, (loss_ax, exposure_ax) = plt.subplots(1, 2, figsize=(12.4, 6.1))
    grouped = {(r["arm"], r["budget_seconds"]): r for r in analysis["by_budget"]}
    for arm in ARMS:
        rows = [grouped[(arm, budget)] for budget in BUDGETS]
        style = dict(color=COLORS[arm], marker=MARKERS[arm], markersize=5, linewidth=1.7, capsize=3)
        loss_ax.errorbar(BUDGETS, [r["validation_bpb"]["mean"] for r in rows],
                         yerr=[r["validation_bpb"]["sample_sd"] for r in rows], label=LABELS[arm], **style)
        exposure_ax.errorbar([r["actual_training_seconds"]["mean"] for r in rows],
                             [r["target_presentations"]["mean"] / 1e6 for r in rows],
                             xerr=[r["actual_training_seconds"]["sample_sd"] for r in rows],
                             yerr=[r["target_presentations"]["sample_sd"] / 1e6 for r in rows], **style)
        for row in rows:
            seeds = row["per_seed"]
            loss_ax.scatter([row["budget_seconds"]] * 3, [r["validation"]["bpb"] for r in seeds],
                            s=15, alpha=.3, color=COLORS[arm], marker=MARKERS[arm], zorder=2)
            exposure_ax.scatter([r["training_seconds"] for r in seeds], [r["targets"] / 1e6 for r in seeds],
                                s=15, alpha=.3, color=COLORS[arm], marker=MARKERS[arm], zorder=2)
    loss_ax.set(title="Development loss at fixed time boundaries", xlabel="Nominal training budget (seconds)",
                ylabel="Validation bits per byte (lower is better)", xticks=BUDGETS, xlim=(12, 63))
    exposure_ax.set(title="Exposure reached in measured training time", xlabel="Actual accumulated training time (seconds)",
                    ylabel="Target-byte presentations (millions)", xticks=(0, 15, 30, 45, 60))
    exposure_ax.set_xlim(left=0)
    exposure_ax.set_ylim(bottom=0)
    for axis in (loss_ax, exposure_ax):
        axis.grid(axis="y", color="#D9DDE2", linewidth=.6)
        axis.set_axisbelow(True)
    figure.suptitle("COG: equal training-time pilot", fontsize=16, fontweight="bold", y=.98)
    figure.text(.5, .925, "5 arms × 3 seeds · fresh 60 s schedule · FP32 · batch 32 · context 1,024", ha="center", fontsize=10)
    handles, labels = loss_ax.get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .89), ncol=5, frameon=False, fontsize=9.5)
    figure.text(.065, .075, "Mean ± sample SD; faint points are individual seeds. Actual time includes the final-update overshoot.", fontsize=9)
    figure.text(.065, .042, "All 0 s initialization scores are retained in the report. Lines connect measured endpoints; no performance extrapolation.", fontsize=9)
    figure.subplots_adjust(left=.07, right=.98, bottom=.19, top=.76, wspace=.27)
    output.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    try:
        for extension in ("png", "svg"):
            path = output / f"{prefix}.{extension}"
            figure.savefig(path, dpi=180, metadata={"Title": "COG equal-training-time pilot"})
            artifacts[extension] = path
    finally:
        plt.close(figure)
    report = output / f"{prefix}_report.md"
    report.write_text(_report(records, analysis, source, prefix), encoding="utf-8")
    artifacts["report"] = report
    analysis_path = output / f"{prefix}_analysis.json"
    analysis_path.write_text(json.dumps(analysis, indent=2, allow_nan=False) + "\n")
    artifacts["analysis"] = analysis_path
    csv_path = output / f"{prefix}_per_seed.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["arm", "seed", "nominal_budget_seconds", "actual_training_seconds", "completed_updates",
                         "target_presentations", "validation_bpb", "validation_targets", "overshoot_seconds", "last_update_seconds"])
        keyed = {(r["arm"], r["seed"]): r for r in records}
        for arm in ARMS:
            for seed in SEEDS:
                fit = keyed[(arm, seed)]
                writer.writerow([arm, seed, 0, 0, 0, 0, fit["initial_validation"]["bpb"], fit["initial_validation"]["targets"], 0, 0])
                for row in sorted(fit["observations"], key=lambda x: x["budget_seconds"]):
                    writer.writerow([arm, seed, row["budget_seconds"], row["training_seconds"], row["step"], row["targets"],
                                     row["validation"]["bpb"], row["validation"]["targets"], row["overshoot_seconds"], row["last_update_seconds"]])
    artifacts["csv"] = csv_path
    manifest = {"schema": "cog-equal-time-plot-v1", "generated_utc": datetime.now(timezone.utc).isoformat(),
                "source": source, "fit_count": len(records), "plot_elapsed_seconds": time.perf_counter() - start,
                "plotter_sha256": _sha(__file__), "analyzer_sha256": _sha(Path(__file__).with_name("analyze_equal_compute.py")),
                "python": platform.python_version(), "numpy": np.__version__, "matplotlib": matplotlib.__version__,
                "all_declared_post_training_checkpoints_in_figure": True, "initial_scores_in_report_and_csv": True,
                "figure_error_bars": "sample standard deviation across three seeds",
                "intermediate_or_future_performance_estimated": False,
                "artifacts": {kind: {"file": path.name, "bytes": path.stat().st_size, "sha256": _sha(path)} for kind, path in artifacts.items()}}
    manifest_path = output / f"{prefix}_plot_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    return {"manifest": str(manifest_path), "artifacts": {kind: str(path) for kind, path in artifacts.items()},
            "plot_elapsed_seconds": manifest["plot_elapsed_seconds"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "evidence")
    parser.add_argument("--prefix", default="gpu_equal_time")
    args = parser.parse_args()
    print(json.dumps(render_report(args.input, args.out_dir, prefix=args.prefix), indent=2))


if __name__ == "__main__":
    main()
