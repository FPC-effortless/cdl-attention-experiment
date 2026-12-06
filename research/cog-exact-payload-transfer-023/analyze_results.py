"""Post-run descriptive analysis of sealed outcomes; no fitting/evaluation."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
RUN = HERE / "evidence" / "run-20261206"
SEEDS = ("10007", "10009", "10037")
REPAIRS = ("native_o4", "native_protected", "matrix_o4", "matrix_protected")


def main():
    outcomes = json.loads((RUN / "OUTCOMES.json").read_text())
    seal = json.loads((RUN / "SELECTION_SEAL.json").read_text())
    rng = np.random.default_rng(20261206)
    summaries, intervals, decisions = [], [], {}
    for panel in ("validation", "retention"):
        for n in ("8", "16"):
            for arm in outcomes[SEEDS[0]][panel][n]["arms"]:
                rows = [outcomes[s][panel][n]["arms"][arm] for s in SEEDS]
                total = sum(r["families"] for r in rows)
                row = {"panel": panel, "records": int(n), "arm": arm,
                       "families": total, "strict_complete": sum(r["strict_complete"] for r in rows),
                       "base_pairs": sum(r["base_pairs"] for r in rows),
                       "individual_correct": sum(r["individual_correct"] for r in rows),
                       "all_view_pairs": sum(r["all_view_pairs"] for r in rows),
                       "per_seed_strict": [r["strict_complete"] for r in rows]}
                row["strict_percent"] = 100 * row["strict_complete"] / total
                if "aggregate_correct" in rows[0]:
                    row["aggregate_correct"] = sum(r["aggregate_correct"] for r in rows)
                if "retention_vs_native" in rows[0]:
                    row["retention_vs_native"] = {
                        key: (max(r["retention_vs_native"][key] for r in rows)
                              if key == "max_abs_logit_change" else sum(r["retention_vs_native"][key] for r in rows))
                        for key in rows[0]["retention_vs_native"]}
                summaries.append(row)
                if arm == "native":
                    continue
                differences = np.array([
                    np.array(outcomes[s][panel][n]["arms"][arm]["strict_correct"], dtype=int)
                    - np.array(outcomes[s][panel][n]["arms"]["native"]["strict_correct"], dtype=int)
                    for s in SEEDS])
                draws = np.zeros(5000)
                for seed_differences in differences:
                    sample = rng.integers(0, len(seed_differences), size=(5000, len(seed_differences)))
                    draws += seed_differences[sample].mean(1) / 3
                low, high = np.quantile(100 * draws, [.025, .975])
                intervals.append({"panel": panel, "records": int(n), "arm": arm,
                                  "difference_percentage_points": float(100 * differences.mean()),
                                  "family_bootstrap_95_percent_interval_pp": [float(low), float(high)],
                                  "per_seed_difference_pp": (100 * differences.mean(1)).tolist()})
    for arm in REPAIRS:
        rows = []
        for seed in SEEDS:
            def change(panel, records):
                data = outcomes[seed][panel][records]["arms"]
                return 100 * (data[arm]["strict_complete"] - data["native"]["strict_complete"]) / 256
            improvement16 = change("validation", "16")
            v8, r8 = change("validation", "8"), change("retention", "8")
            protection = seal["selections"][seed]["update_receipts"][arm].get("protection")
            rows.append({"seed": int(seed), "validation16_gain_pp": improvement16,
                         "validation8_gain_pp": v8, "retention8_gain_pp": r8,
                         "validation16_gain_gate": improvement16 >= 5,
                         "validation8_retention_gate": v8 >= -1,
                         "retention8_gate": r8 >= -1,
                         "numerical_protection_gate": protection["protection_pass"] if protection else None})
        decisions[arm] = {"per_seed": rows,
                          "qualifies_for_larger_scale_training_under_protocol": all(
                              r["validation16_gain_gate"] and r["validation8_retention_gate"] and r["retention8_gate"]
                              and r["numerical_protection_gate"] is not False for r in rows)}
    result = {"status": "DESCRIPTIVE_POST_RUN_ANALYSIS_NO_REFITTING",
              "source_sha256": {name: hashlib.sha256((RUN / name).read_bytes()).hexdigest()
                                for name in ("OUTCOMES.json", "SELECTION_SEAL.json")},
              "rows": summaries, "paired_differences": intervals, "promotion_decisions": decisions,
              "bootstrap": {"seed": 20261206, "draws": 5000,
                            "unit": "five-view base family, paired between arms",
                            "method": "resample families independently within each of three fixed seeds; equal seed weight",
                            "limitation": "conditional on these three checkpoints; not confidence over a population of training seeds"}}
    path = HERE / "evidence" / "ANALYSIS.json"
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    with (HERE / "evidence" / "RESULTS.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["panel", "records", "arm", "strict_complete", "families", "strict_percent", "base_pairs", "all_view_pairs", "individual_correct"])
        writer.writeheader()
        writer.writerows({key: row[key] for key in writer.fieldnames} for row in summaries)
    print(json.dumps({"summary": str(path), "promotion": {k:v["qualifies_for_larger_scale_training_under_protocol"] for k,v in decisions.items()}}))


if __name__ == "__main__":
    main()
