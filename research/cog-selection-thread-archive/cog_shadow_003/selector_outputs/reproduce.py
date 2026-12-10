"""Reproduce artifact/domain checks from authenticated historical data only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import selector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="New output directory; no overwrite")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    source = ROOT / "selector_fixtures/normalized.json"
    phases = []

    def measured(name, function):
        wall, cpu = time.perf_counter(), time.process_time()
        value = function()
        phases.append({"phase": name, "wall_seconds": time.perf_counter() - wall,
                       "cpu_process_seconds": time.process_time() - cpu})
        return value

    def write(name, value):
        with (args.output_dir / name).open("xb") as handle:
            handle.write(selector.canonical_bytes(value))

    artifact = measured("authenticated_full12_ridge_fit", lambda: selector.build_artifact(source))
    write("historical_ridge.json", artifact)
    support = artifact["structural_support"]
    compatible = [{"config_id": "HYPOTHETICAL_REPEAT__" + c["historical_config_id"],
                   "family": c["family"], "temporal_pattern": c["temporal_pattern"],
                   "bank_mode": c["bank_mode"], "address_mode": c["address_mode"],
                   "parameter_count": c["features"]["parameter_count"]} for c in support]
    structure = [
        {"config_id": "STRUCTURE003_native", "family": "cog", "temporal_pattern": "HH",
         "bank_mode": "native", "address_mode": "native", "parameter_count": 16_996_100},
        {"config_id": "STRUCTURE003_rotation", "family": "cog", "temporal_pattern": "rotation",
         "bank_mode": "native", "address_mode": "native", "parameter_count": 16_998_404},
        {"config_id": "STRUCTURE003_anisotropic", "family": "cog", "temporal_pattern": "anisotropic",
         "bank_mode": "native", "address_mode": "native", "parameter_count": 16_998_404},
        {"config_id": "STRUCTURE003_gqa_UNBOUND", "family": "gqa", "temporal_pattern": "attention",
         "bank_mode": "not_applicable", "address_mode": "not_applicable", "parameter_count": None},
    ]
    scaled = [{"config_id": f"SYNTHETIC_DOMAIN_PROBE_{n}", "family": "cog", "temporal_pattern": "NN",
               "bank_mode": "native", "address_mode": "native", "parameter_count": n}
              for n in (100_000_000, 300_000_000, 500_000_000, 1_000_000_000, 2_000_000_000)]
    tie = [dict(compatible[0], config_id="SYNTHETIC_DUPLICATE_A"),
           dict(compatible[0], config_id="SYNTHETIC_DUPLICATE_B"), compatible[-1]]
    summary = {"neural_training_runs": 0, "protected_data_accessed": False,
               "real_campaign_bound": False, "actual_candidate_outcomes_used": False,
               "historical_configurations": 12, "historical_language_seed_rows": 36,
               "budget_credit_fraction": 0.0, "realized_savings_fraction": None, "cases": {}}
    for name, rows in (("hypothetical_compatible_repeat", compatible),
                       ("structure003_declared_architectures", structure),
                       ("synthetic_100m_to_2b_domain_probes", scaled),
                       ("synthetic_duplicate_feature_tie", tie)):
        write(name + "_inputs.json", rows)
        result = measured(name, lambda: selector.rank_candidates(artifact, rows, source))
        write(name + "_result.json", result)
        summary["cases"][name] = {"status": result["status"], "ranking": result["ranking"],
                                  "tie_groups": result["tie_groups"],
                                  "unsupported_count": sum(not r["supported"] for r in result["candidate_assessment"])}
    write("SUMMARY.json", summary)
    resources = {"scope": "This process's offline historical ridge fitting, authentication and domain checks only",
                 "phases": phases, "phase_sum_wall_seconds": sum(p["wall_seconds"] for p in phases),
                 "phase_sum_cpu_process_seconds": sum(p["cpu_process_seconds"] for p in phases),
                 "process_peak_rss_kib_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                 "peak_rss_is_whole_process_not_incremental": True,
                 "phase_times_exclude_output_serialization_and_interpreter_startup": True,
                 "neural_training_runs": 0, "gpu_training_seconds": 0,
                 "energy_joules": None, "currency_cost": None, "realized_savings_fraction": None}
    write("RESOURCE_RECEIPT.json", resources)
    print(json.dumps({"output_dir": str(args.output_dir), "summary": summary, "resources": resources}, indent=2))


if __name__ == "__main__":
    main()
