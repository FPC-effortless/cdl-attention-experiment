"""Exercise the offline contract with conspicuously synthetic data only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from fixtures import FIXTURE_RIDGE_ORDER, fixture_endpoints, fixture_plan
from shadow import adjudicate, lock_decisions


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="A new directory for synthetic receipts")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    summary = {"synthetic_only": True, "real_training_runs": 0,
               "real_campaign_bound": False, "cases": {}}
    cases = {
        "missed_joint_candidate": (FIXTURE_RIDGE_ORDER, True, False),
        "retained_joint_candidate": (["joint_candidate", "fast_language", "weak_memory"], True, False),
        "no_qualified_candidate": (FIXTURE_RIDGE_ORDER, False, False),
        "incomplete_cohort": (FIXTURE_RIDGE_ORDER, True, True),
    }
    for name, (order, competent, missing) in cases.items():
        plan = fixture_plan()
        plan["campaign_id"] += "--" + name
        case_dir = args.output_dir / name
        receipt = lock_decisions(plan, order, case_dir)
        rows = fixture_endpoints(plan, receipt, memory_competence=competent)
        if missing:
            rows.pop()
        result = adjudicate(plan, case_dir / "decision.json", receipt, rows)
        write_json(case_dir / "synthetic_plan.json", plan)
        write_json(case_dir / "synthetic_endpoints.json", rows)
        write_json(case_dir / "adjudication.json", result)
        summary["cases"][name] = {
            "status": result["status"],
            "joint_qualified_count": result["joint_qualified_count"],
            "ridge_excludes_any_qualified": result["policies"]["ridge"]["excludes_any_qualified"],
            "budget_credit_fraction": result["budget_credit_fraction"],
            "realized_savings_fraction": result["realized_savings_fraction"],
        }
    assert summary["cases"]["missed_joint_candidate"]["ridge_excludes_any_qualified"] is True
    assert summary["cases"]["retained_joint_candidate"]["ridge_excludes_any_qualified"] is False
    assert summary["cases"]["no_qualified_candidate"]["status"] == "uninformative_for_competent_model_elimination"
    assert summary["cases"]["incomplete_cohort"]["status"] == "incomplete"
    write_json(args.output_dir / "SUMMARY.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
