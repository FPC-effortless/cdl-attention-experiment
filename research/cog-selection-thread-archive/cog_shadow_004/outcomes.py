"""Post-decision language and joint-memory scoring; no policy selection API."""
from __future__ import annotations

import math
from policies import canonical_bytes


SPEC_KEYS = {"schema", "panel_id", "candidate_ids", "seed_ids", "terminal_horizon", "data_role",
             "evidence_class", "adequacy_status", "language_gate_bpb", "memory_gates",
             "minimum_training_targets", "minimum_memory_examples"}
ROW_KEYS = {"config_id", "seed", "status", "resource_horizon", "role", "protected",
            "training_targets", "memory_examples", "language_bpb", "memory"}
ROLES = {"archived_development": "historical_development", "synthetic_fixture": "synthetic_development",
         "prospective_development": "qualification_development"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def validate_spec(spec):
    require(isinstance(spec, dict) and set(spec) == SPEC_KEYS, "Invalid endpoint specification fields")
    canonical_bytes(spec)
    require(spec["schema"] == "cog-shadow-panel-endpoints-v1", "Unsupported endpoint schema")
    require(isinstance(spec["panel_id"], str) and spec["panel_id"], "Panel required")
    ids, seeds = spec["candidate_ids"], spec["seed_ids"]
    require(isinstance(ids, list) and len(ids) >= 3 and all(isinstance(x, str) and x for x in ids)
            and len(set(ids)) == len(ids), "Distinct candidate IDs required")
    require(isinstance(seeds, list) and seeds and all(type(s) is int and s >= 0 for s in seeds)
            and len(set(seeds)) == len(seeds), "Distinct seed IDs required")
    require(finite(spec["terminal_horizon"]) and spec["terminal_horizon"] > 0, "Positive terminal horizon required")
    require(spec["evidence_class"] in ROLES and spec["data_role"] == ROLES[spec["evidence_class"]],
            "Data role disagrees with evidence class; protected evaluation is forbidden")
    adequacy = spec["adequacy_status"]
    allowed = {"archived_development": "screening_only", "synthetic_fixture": "synthetic_adequate",
               "prospective_development": "prospectively_reviewed"}
    require(adequacy == allowed[spec["evidence_class"]], "Evidence does not establish the declared adequacy role")
    require(spec["language_gate_bpb"] is None or (finite(spec["language_gate_bpb"]) and spec["language_gate_bpb"] >= 0),
            "Invalid absolute language gate")
    require(isinstance(spec["memory_gates"], dict) and all(isinstance(m, str) and m and finite(v) and 0 <= v <= 1
            for m, v in spec["memory_gates"].items()), "Memory thresholds must be named fractions")
    for field in ("minimum_training_targets", "minimum_memory_examples"):
        require(type(spec[field]) is int and spec[field] >= 0, "Invalid exposure floor")
    if adequacy != "screening_only":
        require(spec["language_gate_bpb"] is not None and spec["memory_gates"]
                and spec["minimum_training_targets"] > 0, "Joint qualification requires language, memory and exposure gates")


def adjudicate(spec, rows, shortlists):
    """Score immutable supplied choices only after complete endpoint inventory.

    Scientific adequacy and provenance are independently reviewed declarations,
    never established by the arithmetic below. Every seed must pass all gates.
    """
    validate_spec(spec)
    canonical_bytes(rows)
    require(isinstance(rows, list) and isinstance(shortlists, dict), "Endpoint list and shortlist mapping required")
    ids, seeds = spec["candidate_ids"], spec["seed_ids"]
    expected = {(cid, seed) for cid in ids for seed in seeds}
    for name, chosen in shortlists.items():
        require(isinstance(name, str) and name, "Policy ID required")
        require(chosen is None or (isinstance(chosen, list) and len(chosen) == 2
                and len(set(chosen)) == 2 and set(chosen) <= set(ids)), "Invalid policy shortlist")
    seen, incomplete, observed = set(), [], {}
    for row in rows:
        require(isinstance(row, dict) and set(row) == ROW_KEYS, "Unexpected or missing endpoint fields")
        require(isinstance(row["config_id"], str) and type(row["seed"]) is int, "Invalid endpoint identity")
        key = row["config_id"], row["seed"]
        require(key in expected and key not in seen, "Duplicate or unknown endpoint")
        seen.add(key)
        require(row["role"] == spec["data_role"] and row["protected"] is False, "Protected or wrong-role endpoint")
        require(row["status"] in ("complete", "failed", "incomplete"), "Unknown endpoint status")
        if row["status"] != "complete":
            incomplete.append({"config_id": key[0], "seed": key[1], "reason": row["status"]})
            continue
        require(finite(row["resource_horizon"]) and row["resource_horizon"] == spec["terminal_horizon"],
                "Endpoint is not at the declared full resource horizon")
        require(finite(row["language_bpb"]) and row["language_bpb"] >= 0, "Invalid language endpoint")
        require(type(row["training_targets"]) is int and row["training_targets"] >= 0, "Invalid training exposure")
        require(row["memory_examples"] is None or (type(row["memory_examples"]) is int and row["memory_examples"] >= 0),
                "Invalid memory exposure")
        memory = row["memory"]
        require(memory is None or (isinstance(memory, dict) and set(memory) == set(spec["memory_gates"])
                and all(finite(v) and 0 <= v <= 1 for v in memory.values())), "Invalid memory outcome inventory")
        reason = None
        if row["training_targets"] < spec["minimum_training_targets"]:
            reason = "underbudget_training"
        if spec["memory_gates"] and (memory is None or row["memory_examples"] is None):
            reason = "missing_required_memory"
        elif spec["memory_gates"] and row["memory_examples"] < spec["minimum_memory_examples"]:
            reason = "underbudget_memory"
        if reason:
            incomplete.append({"config_id": key[0], "seed": key[1], "reason": reason})
        observed[key] = row
    incomplete.extend({"config_id": cid, "seed": seed, "reason": "missing"} for cid, seed in sorted(expected - seen))
    complete = not incomplete
    language = None if not complete else {cid: math.fsum(observed[cid, s]["language_bpb"] / len(seeds) for s in seeds) for cid in ids}
    eligible_joint = complete and spec["adequacy_status"] != "screening_only"
    qualified = None
    if eligible_joint:
        qualified = sorted(cid for cid in ids if all(
            observed[cid, seed]["language_bpb"] <= spec["language_gate_bpb"]
            and all(observed[cid, seed]["memory"][metric] >= bound for metric, bound in spec["memory_gates"].items())
            for seed in seeds))
    oracle = min(language.values()) if language is not None else None
    winners = sorted(cid for cid in ids if language[cid] == oracle) if language is not None else None
    results = {}
    for name, selected in shortlists.items():
        available = selected is not None
        excluded = sorted(set(qualified) - set(selected)) if qualified is not None and available else None
        retained = sorted(set(qualified) & set(selected)) if qualified is not None and available else None
        results[name] = {
            "status": "choice_unavailable" if not available else "endpoints_incomplete" if not complete else "scored",
            "selected_config_ids": selected,
            "best_selected_language_bpb": min(language[cid] for cid in selected) if language is not None and available else None,
            "language_regret_bpb": min(language[cid] for cid in selected) - oracle if language is not None and available else None,
            "retains_language_winner": bool(set(winners) & set(selected)) if winners is not None and available else None,
            "excluded_joint_qualifiers": excluded, "retained_joint_qualifiers": retained,
            "excludes_any_joint_qualifier": bool(excluded) if qualified and available else None,
            "loses_all_joint_qualifiers": not bool(retained) if qualified and available else None,
            "joint_qualifier_miss_rate": len(excluded) / len(qualified) if qualified and available else None,
        }
    status = "incomplete" if not complete else "language_only_screening" if not eligible_joint else "uninformative_no_joint_qualifier" if not qualified else "complete_joint_adjudication"
    return {"schema": "cog-shadow-panel-adjudication-v1", "panel_id": spec["panel_id"],
            "status": status, "evidence_class": spec["evidence_class"], "adequacy_status": spec["adequacy_status"],
            "complete_endpoint_inventory": complete, "incomplete_endpoints": incomplete,
            "configuration_mean_language_bpb": language, "language_winners": winners,
            "joint_qualified_config_ids": qualified, "joint_qualified_count": len(qualified) if qualified is not None else None,
            "policies": results, "actual_all_arm_completion_required": True,
            "scientific_adequacy_independently_verified": False,
            "budget_credit_fraction": 0.0, "realized_savings_fraction": None}
