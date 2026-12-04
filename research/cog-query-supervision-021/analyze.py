"""Reject incomplete/mismatched matrices before paired research reporting."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

FAMILIES = ("cog", "delta", "gru", "attention")
FRACTIONS = (0.0, 0.05, 1.0)
SEEDS = (10007, 10009, 10037)
PANELS = {f"{n}_{p}" for n in (8, 16) for p in
          ("test_seen", "test_held_pairs", "test_held_layouts", "test_joint")}


def validate_panel(panel):
    if panel.get("families") != 256 or panel.get("views_per_family") != 5:
        raise ValueError("Evaluation dimensions differ from the frozen contract")
    for array, count in (("family_success", "complete_families"), ("base_success", "base_exact")):
        values = panel.get(array)
        if not isinstance(values, list) or len(values) != 256 or any(type(v) is not bool for v in values):
            raise ValueError("Success arrays must contain exactly 256 booleans")
        if type(panel.get(count)) is not int or panel[count] != sum(values):
            raise ValueError("Reported success count differs from base-family evidence")
    if any(full and not base for full, base in zip(panel["family_success"], panel["base_success"])):
        raise ValueError("Complete family cannot have an incorrect base view")
    for name, maximum in (("individual_correct", 2560), ("aggregate_correct", 1280),
                          ("support_pair_correct_base", 256)):
        if type(panel.get(name)) is not int or not 0 <= panel[name] <= maximum:
            raise ValueError("Invalid evaluation count")
    complete, base = panel["complete_families"], panel["base_exact"]
    minimum_individual = 10 * complete + 2 * (base - complete)
    maximum_individual = 10 * complete + 9 * (256 - complete)
    if not minimum_individual <= panel["individual_correct"] <= maximum_individual:
        raise ValueError("Individual answer count contradicts family/base success")
    if panel.get("individual_total") != 2560 or panel.get("aggregate_total") != 1280:
        raise ValueError("Incorrect dependent-view denominator")
    digest = panel.get("input_sha256", "")
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Invalid input identity digest")


def load_results(roots):
    results = {}
    for root in roots:
        for path in Path(root).rglob("result.json"):
            row = json.loads(path.read_text())
            if row.get("study") != "COG-QUERY-SUPERVISION-021":
                continue
            key = (row["family"], row["label_fraction"], row["seed"])
            if key in results:
                raise ValueError(f"Duplicate fit receipt: {key}")
            if row.get("engineering_only") is not False or row.get("status") != "completed":
                raise ValueError(f"Nonterminal or engineering fit cannot count: {key}")
            if (row.get("steps") != 2700 or row.get("batch_size") != 32
                    or row.get("completed_steps") != 2700 or row.get("history_exposures") != 86400
                    or row.get("packed_record_presentations") != 691200):
                raise ValueError(f"Unequal exposure: {key}")
            labels = int(86400 * row["label_fraction"])
            if row.get("supplied_label_episodes") != labels or row.get("supplied_contributor_targets") != 2 * labels:
                raise ValueError(f"Incorrect label exposure: {key}")
            if row.get("replay_exact") is not True:
                raise ValueError(f"Checkpoint replay missing: {key}")
            gpu = row.get("environment", {}).get("gpu")
            if not isinstance(gpu, str) or not gpu.strip() or not str(row.get("environment", {}).get("device", "")).startswith("cuda"):
                raise ValueError(f"Actual accelerator identity missing: {key}")
            if set(row.get("evaluation", {})) != PANELS:
                raise ValueError("Missing or unexpected evaluation panels")
            for panel in row["evaluation"].values():
                validate_panel(panel)
            for name in ("training_wall_seconds", "training_compute_seconds", "elapsed_seconds"):
                value = row.get(name)
                if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
                    raise ValueError("Invalid timing measurement")
            if type(row.get("parameters")) is not int or row["parameters"] <= 0:
                raise ValueError("Invalid trainable parameter count")
            checkpoint = path.parent / "terminal.pt"
            if not checkpoint.is_file() or hashlib.sha256(checkpoint.read_bytes()).hexdigest() != row["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint custody/hash mismatch: {key}")
            results[key] = row
    expected = {(f, a, s) for f in FAMILIES for a in FRACTIONS for s in SEEDS}
    if set(results) != expected:
        raise ValueError(f"Incomplete or unexpected matrix; missing={sorted(expected-set(results))}; extra={sorted(set(results)-expected)}")
    source_ids = {json.dumps(r["source"], sort_keys=True) for r in results.values()}
    if len(source_ids) != 1:
        raise ValueError("Source identities differ across fits")
    counts = [r["parameters"] for r in results.values()]
    if max(counts) / min(counts) > 1.01:
        raise ValueError("Parameter matching exceeds one percent")
    for seed in SEEDS:
        rows = [r for key, r in results.items() if key[2] == seed]
        if len({r["training_data_sha256"] for r in rows}) != 1:
            raise ValueError("Paired training tapes differ")
        for fraction in FRACTIONS:
            paired = [r for r in rows if r["label_fraction"] == fraction]
            if len({r["supervision_mask_sha256"] for r in paired}) != 1:
                raise ValueError("Paired supervision masks differ")
        for family in FAMILIES:
            paired = [r for r in rows if r["family"] == family]
            if len({r["initial_state_sha256"] for r in paired}) != 1:
                raise ValueError("Supervision comparison changed model initialization")
        for panel in rows[0]["evaluation"]:
            if len({r["evaluation"][panel]["input_sha256"] for r in rows}) != 1:
                raise ValueError("Paired evaluation inputs differ")
    return results


def paired_interval(left, right, repeats=2000):
    """Resample seeds, then base families within seed; never resample views."""
    left, right = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if left.shape != right.shape or left.ndim != 2 or left.shape[0] != 3:
        raise ValueError("Expected matched [three seeds, base families] outcomes")
    rng = np.random.default_rng(210036)
    differences = left - right
    samples = []
    for _ in range(repeats):
        seed_ids = rng.integers(0, len(left), len(left))
        samples.append(np.mean([differences[s, rng.integers(0, left.shape[1], left.shape[1])].mean()
                                for s in seed_ids]))
    return {"mean_difference": float(differences.mean()),
            "interval_95": np.quantile(samples, [0.025, 0.975]).tolist(),
            "method": "paired hierarchical bootstrap; three seeds, base-family units",
            "limitations": "three seeds; developmental synthetic panels; exploratory pairwise intervals"}


def summarize(results):
    table = []
    for family in FAMILIES:
        for fraction in FRACTIONS:
            rows = [results[(family, fraction, seed)] for seed in SEEDS]
            panels = {}
            for panel in rows[0]["evaluation"]:
                scores = [r["evaluation"][panel] for r in rows]
                panels[panel] = {"complete": [s["complete_families"] for s in scores],
                                 "families_per_seed": scores[0]["families"],
                                 "mean_fraction": float(np.mean([s["complete_families"] / s["families"] for s in scores]))}
            near = [r["evaluation"]["8_test_seen"] for r in rows]
            table.append({"family": family, "label_fraction": fraction,
                          "near_gate_all_seeds": all(s["complete_families"] / s["families"] >= .98 for s in near),
                          "panels": panels, "mean_training_seconds": float(np.mean([r["training_wall_seconds"] for r in rows]))})
    comparisons = []
    for fraction in FRACTIONS:
        for baseline in ("delta", "gru", "attention"):
            for panel in results[("cog", fraction, SEEDS[0])]["evaluation"]:
                a = [results[("cog", fraction, s)]["evaluation"][panel]["family_success"] for s in SEEDS]
                b = [results[(baseline, fraction, s)]["evaluation"][panel]["family_success"] for s in SEEDS]
                comparisons.append({"candidate": "cog", "baseline": baseline, "label_fraction": fraction,
                                    "panel": panel, **paired_interval(a, b)})
    supervision_comparisons = []
    for family in FAMILIES:
        for fraction, reference_fraction in ((0.05, 0.0), (1.0, 0.05), (1.0, 0.0)):
            for panel in results[(family, fraction, SEEDS[0])]["evaluation"]:
                a = [results[(family, fraction, s)]["evaluation"][panel]["family_success"] for s in SEEDS]
                b = [results[(family, reference_fraction, s)]["evaluation"][panel]["family_success"] for s in SEEDS]
                supervision_comparisons.append({"family": family, "label_fraction": fraction,
                                                "reference_label_fraction": reference_fraction,
                                                "panel": panel, **paired_interval(a, b)})
    return {"study": "COG-QUERY-SUPERVISION-021", "complete_fits": len(results),
            "history_presentations": 3110400, "optimizer_updates": 97200,
            "table": table, "paired_comparisons": comparisons,
            "paired_supervision_comparisons": supervision_comparisons,
            "qualification": "Bounded synthetic study; independent review and baseline competence required",
            "general_language_or_scale_promotion": False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    summary = summarize(load_results(args.roots))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"complete_fits": summary["complete_fits"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
