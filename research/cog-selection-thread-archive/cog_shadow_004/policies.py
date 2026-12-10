"""Pure offline shadow policies with strictly revealed preterminal observations.

Every actual arm remains required. These functions produce hypothetical resource
paths; they cannot stop, train, schedule or evaluate a model. Candidate identity,
source/data provenance and raw-seed aggregation are authenticated by the caller.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
import random


POLICY_IDS = ("ridge", "random_prerun", "random_after_prefix", "prefix_loss",
              "successive_halving", "learning_curve", "diversity_preserving")
MANIFEST_KEYS = {"schema", "campaign_id", "panel_id", "observation_mode", "seed_ids",
                 "candidates", "shortlist_size", "random_seed", "resource_unit",
                 "prefix_milestones", "terminal_horizon", "prefix_cutoff", "halving_rungs",
                 "curve_cutoff", "curve_form", "diversity_cutoff", "diversity_quotas", "ridge"}
OBSERVATION_KEYS = {"config_id", "milestone", "training_seconds", "training_targets", "language_bpb"}


def canonical_bytes(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"),
                       ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _hash(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def validate_manifest(manifest):
    _require(isinstance(manifest, dict) and set(manifest) == MANIFEST_KEYS,
             "Unexpected or missing policy manifest fields; outcomes are forbidden")
    canonical_bytes(manifest)
    _require(manifest["schema"] == "cog-shadow-policies-v1", "Unknown policy manifest schema")
    for field in ("campaign_id", "panel_id"):
        _require(isinstance(manifest[field], str) and manifest[field].strip(), "Campaign and panel identity required")
    mode, seeds = manifest["observation_mode"], manifest["seed_ids"]
    _require(mode in ("single_seed", "paired_seed_mean"), "Observation mode must be explicit")
    _require(isinstance(seeds, list) and seeds and all(type(s) is int and s >= 0 for s in seeds)
             and len(seeds) == len(set(seeds)), "Distinct declared seed identities required")
    _require(len(seeds) == 1 if mode == "single_seed" else len(seeds) >= 3,
             "Single-seed or at least three paired-seed mean observations required")
    candidates = manifest["candidates"]
    _require(isinstance(candidates, list) and len(candidates) >= 3, "At least three candidate configurations required")
    ids = []
    for candidate in candidates:
        _require(isinstance(candidate, dict) and set(candidate) == {"config_id", "stratum"},
                 "Candidate metadata accepts identity and predeclared stratum only")
        _require(all(isinstance(candidate[k], str) and candidate[k].strip() for k in candidate),
                 "Candidate and stratum identities required")
        ids.append(candidate["config_id"])
    _require(len(ids) == len(set(ids)), "Duplicate candidate")
    _require(type(manifest["shortlist_size"]) is int and manifest["shortlist_size"] == 2,
             "The primary contract fixes size-two shortlists")
    _require(type(manifest["random_seed"]) is int and manifest["random_seed"] >= 0, "Random seed must be a nonnegative integer")
    _require(manifest["resource_unit"] == "training_loop_seconds", "Only explicit training-loop-second rungs are supported")
    milestones = manifest["prefix_milestones"]
    horizon = manifest["terminal_horizon"]
    _require(isinstance(milestones, list) and milestones and _finite(horizon) and horizon > 0,
             "Explicit prefix milestones and terminal horizon required")
    _require(all(_finite(m) and 0 < m < horizon for m in milestones)
             and all(a < b for a, b in zip(milestones, milestones[1:])),
             "Prefix milestones must increase strictly and remain below terminal horizon")
    for field in ("prefix_cutoff", "curve_cutoff", "diversity_cutoff"):
        _require(_finite(manifest[field]) and manifest[field] in milestones, "Policy cutoff must be a declared prefix milestone")
    rungs = manifest["halving_rungs"]
    _require(isinstance(rungs, list) and rungs, "Prespecified halving rungs required")
    last_milestone, last_count = 0, len(ids)
    for rung in rungs:
        _require(isinstance(rung, dict) and set(rung) == {"milestone", "survivors"}, "Malformed halving rung")
        _require(_finite(rung["milestone"]) and rung["milestone"] in milestones and rung["milestone"] > last_milestone,
                 "Halving rungs must be increasing declared prefixes")
        _require(type(rung["survivors"]) is int and 2 <= rung["survivors"] < last_count,
                 "Each halving rung must reduce the candidate count")
        last_milestone, last_count = rung["milestone"], rung["survivors"]
    _require(last_count == 2, "Final halving shortlist must have two candidates")
    _require(manifest["curve_form"] in ("log_time", "inverse_sqrt"), "Curve basis must be frozen in advance")
    quotas = manifest["diversity_quotas"]
    _require(isinstance(quotas, dict) and quotas and all(isinstance(s, str) and s.strip()
             and type(n) is int and n > 0 for s, n in quotas.items()), "Positive named diversity quotas required")
    ridge = manifest["ridge"]
    _require(isinstance(ridge, dict) and set(ridge) == {"status", "ranking", "decision_sha256"},
             "Ridge requires an externally authenticated status/order receipt")
    _require(_hash(ridge["decision_sha256"]), "Ridge decision digest is unbound")
    _require(ridge["status"] in ("ranked_structural_support_only", "abstain_out_of_domain"), "Unsupported ridge status")
    if ridge["status"] == "ranked_structural_support_only":
        _require(isinstance(ridge["ranking"], list) and all(isinstance(x, str) for x in ridge["ranking"])
                 and sorted(ridge["ranking"]) == sorted(ids), "Ridge order must include the exact complete cohort")
    else:
        _require(ridge["ranking"] is None, "An abstaining ridge cannot provide a ranking")


def _new_policy(ids):
    return {"status": "pending", "reason": None, "finalists": None,
            "hypothetical_active_ids": sorted(ids), "decisions": [], "funded_stages": [],
            "last_paid_milestone": dict.fromkeys(sorted(ids), 0),
            "last_paid_is_hypothetical": True, "forecast": None}


def _abstain(policy, reason):
    policy.update(status="abstained", reason=reason, finalists=None, hypothetical_active_ids=None)


def _select(policy, manifest, milestone, eligible, selected, *, ranking=None, score_kind=None):
    policy["decisions"].append({"milestone": milestone, "eligible_ids": sorted(eligible),
                                "retained_ids": selected.copy(), "ranking": ranking,
                                "score_kind": score_kind})
    if milestone > 0:
        policy["funded_stages"].append({"rung": milestone, "active_ids": sorted(eligible)})
        for cid in eligible:
            policy["last_paid_milestone"][cid] = milestone
    policy["hypothetical_active_ids"] = selected.copy()


def _finalize(policy, manifest, selected):
    policy["status"] = "selected"
    policy["finalists"] = selected.copy()
    for cid in selected:
        policy["last_paid_milestone"][cid] = manifest["terminal_horizon"]


def _base(manifest):
    ids = sorted(c["config_id"] for c in manifest["candidates"])
    policies = {name: _new_policy(ids) for name in POLICY_IDS}
    ridge = policies["ridge"]
    if manifest["ridge"]["status"] == "abstain_out_of_domain":
        _abstain(ridge, "ridge_out_of_domain")
    else:
        order = manifest["ridge"]["ranking"].copy()
        _select(ridge, manifest, 0, ids, order[:2], ranking=order, score_kind="authenticated_external_static_language_prediction")
        _finalize(ridge, manifest, order[:2])
    chosen = random.Random(manifest["random_seed"]).sample(ids, 2)
    _select(policies["random_prerun"], manifest, 0, ids, chosen, score_kind="uniform_without_replacement")
    _finalize(policies["random_prerun"], manifest, chosen)
    if sum(m <= manifest["curve_cutoff"] for m in manifest["prefix_milestones"]) < 4:
        _abstain(policies["learning_curve"], "fewer_than_four_prespecified_preterminal_points")
    strata = {c["stratum"] for c in manifest["candidates"]}
    counts = {s: sum(c["stratum"] == s for c in manifest["candidates"]) for s in strata}
    quotas = manifest["diversity_quotas"]
    diversity = policies["diversity_preserving"]
    diversity["required_stratum_quotas"] = deepcopy(quotas)
    diversity["strata_without_declared_quota"] = sorted(strata - set(quotas))
    diversity["all_strata_coverage_required"] = set(quotas) == strata
    if sum(quotas.values()) > 2 or any(counts.get(s, 0) < n for s, n in quotas.items()):
        _abstain(diversity, "declared_diversity_quotas_infeasible_for_size_two")
    return {"schema": "cog-shadow-policy-state-v1", "campaign_id": manifest["campaign_id"],
            "panel_id": manifest["panel_id"], "manifest_sha256": digest(manifest),
            "history_batches": [], "last_milestone": 0,
            "next_milestone": manifest["prefix_milestones"][0], "policies": policies,
            "actual_required_config_ids": ids, "actual_early_stopping_enabled": False,
            "actual_full_completion_required": True, "budget_credit_fraction": 0.0,
            "realized_savings_fraction": None, "caller_rank_independently_verified": False,
            "seed_aggregation_independently_verified": False,
            "external_timestamp_attested": False}


def _validate_batch(manifest, batch, index, previous):
    _require(isinstance(batch, list), "Each advance needs one complete cohort prefix batch")
    expected = manifest["prefix_milestones"][index]
    ids = {c["config_id"] for c in manifest["candidates"]}
    seen = set()
    rows = []
    for row in batch:
        _require(isinstance(row, dict) and set(row) == OBSERVATION_KEYS,
                 "Observation fields must contain only revealed language/resource prefix values")
        cid = row["config_id"]
        _require(isinstance(cid, str) and cid in ids and cid not in seen, "Unexpected or duplicate prefix candidate")
        seen.add(cid)
        _require(_finite(row["milestone"]) and row["milestone"] == expected, "Future, terminal or out-of-order milestone")
        _require(_finite(row["training_seconds"]) and expected <= row["training_seconds"] < manifest["terminal_horizon"],
                 "Measured training must reach the rung and remain preterminal")
        _require(type(row["training_targets"]) is int and row["training_targets"] > 0, "Positive integer target exposure required")
        _require(_finite(row["language_bpb"]) and row["language_bpb"] >= 0, "Finite nonnegative development language BPB required")
        if previous:
            _require(row["training_seconds"] > previous[cid]["training_seconds"]
                     and row["training_targets"] > previous[cid]["training_targets"],
                     "Measured time and target exposure must increase strictly")
        rows.append(deepcopy(row))
    _require(seen == ids, "Every actual candidate must provide the same revealed prefix milestone")
    return sorted(rows, key=lambda x: x["config_id"])


def _order(scores):
    _require(all(_finite(v) for v in scores.values()), "Nonfinite policy score")
    return sorted(scores, key=lambda cid: (scores[cid], cid))


def _forecast(manifest, histories):
    transform = math.log if manifest["curve_form"] == "log_time" else lambda t: t ** -0.5
    forecasts, diagnostics = {}, {}
    for cid, points in histories.items():
        _require(len(points) >= 4, "Four prefix points required")
        x, y = [transform(p["training_seconds"]) for p in points], [p["language_bpb"] for p in points]
        mx, my = math.fsum(v / len(x) for v in x), math.fsum(v / len(y) for v in y)
        variance = math.fsum((v - mx) ** 2 for v in x)
        _require(variance > 0 and math.isfinite(variance), "Unidentifiable curve basis")
        slope = math.fsum((a - mx) * (b - my) for a, b in zip(x, y)) / variance
        intercept = my - slope * mx
        forecast = intercept + slope * transform(manifest["terminal_horizon"])
        improving = slope < 0 if manifest["curve_form"] == "log_time" else slope > 0
        if not improving:
            forecast = y[-1]
        _require(all(math.isfinite(v) for v in (slope, intercept, forecast)), "Nonfinite curve fit")
        residual_mae = math.fsum(abs(b - (intercept + slope * a)) / len(y) for a, b in zip(x, y))
        _require(math.isfinite(residual_mae), "Nonfinite curve residual")
        forecasts[cid] = max(0.0, forecast)
        diagnostics[cid] = {"slope": slope, "intercept": intercept, "prefix_residual_mae": residual_mae,
                            "prefix_points": len(points), "used_constant_last_for_nonimproving_fit": not improving}
    return {"form": manifest["curve_form"], "predicted_language_bpb": forecasts,
            "diagnostics": diagnostics, "calibrated_uncertainty": False,
            "claim": "Fixed four-or-more-point exploratory extrapolation; no prospective calibration established"}


def _step(manifest, state, rows):
    milestone = rows[0]["milestone"]
    scores = {r["config_id"]: r["language_bpb"] for r in rows}
    ids = sorted(scores)
    policies = state["policies"]
    if milestone == manifest["prefix_cutoff"]:
        order = _order(scores)
        p = policies["prefix_loss"]
        _select(p, manifest, milestone, ids, order[:2], ranking=order, score_kind="revealed_prefix_language_bpb")
        _finalize(p, manifest, order[:2])
        chosen = random.Random(manifest["random_seed"]).sample(ids, 2)
        p = policies["random_after_prefix"]
        _select(p, manifest, milestone, ids, chosen, score_kind="same_precommitted_uniform_draw_after_paid_prefix")
        _finalize(p, manifest, chosen)
    rung = next((r for r in manifest["halving_rungs"] if r["milestone"] == milestone), None)
    if rung:
        p = policies["successive_halving"]
        eligible = p["hypothetical_active_ids"]
        order = _order({cid: scores[cid] for cid in eligible})
        selected = order[:rung["survivors"]]
        _select(p, manifest, milestone, eligible, selected, ranking=order, score_kind="revealed_survivor_prefix_language_bpb")
        if rung == manifest["halving_rungs"][-1]:
            _finalize(p, manifest, selected)
    p = policies["learning_curve"]
    if p["status"] == "pending" and milestone <= manifest["curve_cutoff"]:
        p["funded_stages"].append({"rung": milestone, "active_ids": ids})
        for cid in ids:
            p["last_paid_milestone"][cid] = milestone
        if milestone == manifest["curve_cutoff"]:
            histories = {cid: [next(r for r in batch if r["config_id"] == cid)
                               for batch in state["history_batches"]] for cid in ids}
            try:
                p["forecast"] = _forecast(manifest, histories)
                order = _order(p["forecast"]["predicted_language_bpb"])
                # The final prefix is already funded above; do not count it twice.
                p["decisions"].append({"milestone": milestone, "eligible_ids": ids,
                                       "retained_ids": order[:2], "ranking": order,
                                       "score_kind": "uncalibrated_fixed_basis_language_forecast"})
                p["hypothetical_active_ids"] = order[:2]
                _finalize(p, manifest, order[:2])
            except (ValueError, OverflowError, ZeroDivisionError):
                _abstain(p, "curve_numerically_unidentifiable")
    p = policies["diversity_preserving"]
    if p["status"] == "pending" and milestone == manifest["diversity_cutoff"]:
        strata = {c["config_id"]: c["stratum"] for c in manifest["candidates"]}
        order = _order(scores)
        selected = []
        for stratum, quota in sorted(manifest["diversity_quotas"].items()):
            selected.extend([cid for cid in order if strata[cid] == stratum][:quota])
        selected.extend(cid for cid in order if cid not in selected)
        selected = selected[:2]
        _select(p, manifest, milestone, ids, selected, ranking=order, score_kind="declared_stratum_quota_then_prefix_language")
        _finalize(p, manifest, selected)
        p["retained_strata"] = sorted({strata[cid] for cid in selected})
        p["uncovered_strata"] = sorted(set(strata.values()) - set(p["retained_strata"]))


def _replay(manifest, batches):
    validate_manifest(manifest)
    _require(isinstance(batches, list) and len(batches) <= len(manifest["prefix_milestones"]), "Invalid revealed history length")
    state = _base(manifest)
    previous = {}
    for index, batch in enumerate(batches):
        rows = _validate_batch(manifest, batch, index, previous)
        state["history_batches"].append(rows)
        _step(manifest, state, rows)
        previous = {r["config_id"]: r for r in rows}
        state["last_milestone"] = rows[0]["milestone"]
        state["next_milestone"] = manifest["prefix_milestones"][index + 1] if index + 1 < len(manifest["prefix_milestones"]) else None
    state["state_sha256"] = digest(state)
    return state


def initialize(manifest):
    return _replay(manifest, [])


def advance(manifest, state, observations):
    """Return a new verified state; neither the input state nor batch is mutated."""
    _require(isinstance(state, dict) and isinstance(state.get("history_batches"), list), "Invalid policy state")
    expected = _replay(manifest, state["history_batches"])
    _require(canonical_bytes(expected) == canonical_bytes(state), "Policy state does not reproduce from committed manifest and prefix history")
    _require(state["next_milestone"] is not None, "All preterminal milestones already revealed; endpoints are forbidden")
    return _replay(manifest, state["history_batches"] + [observations])


def policy_paths(manifest, state):
    """Return hypothetical stages funded TO each rung, not actual saved work.

    Parent accounting expands config IDs to its bound seed inventory. Previously
    funded stages survive later abstention. No available path remains null;
    neither partial work nor null is a zero-cost successful policy.
    """
    expected = _replay(manifest, state["history_batches"])
    _require(canonical_bytes(expected) == canonical_bytes(state), "Invalid policy state")
    paths = []
    for name, policy in state["policies"].items():
        stages = deepcopy(policy["funded_stages"]) or None
        if policy["status"] == "selected":
            stages = deepcopy(policy["funded_stages"])
            stages.append({"rung": manifest["terminal_horizon"], "active_ids": sorted(policy["finalists"])})
        paths.append({"policy_id": name, "status": policy["status"], "reason": policy["reason"], "stages": stages,
                      "final_horizon_reached": policy["status"] == "selected"})
    return paths


def synthetic_manifest():
    """Small fictional input contract. It is not a proposed real training budget."""
    ids = ["fast_a", "fast_b", "fast_c", "memory_a", "memory_b"]
    return {"schema": "cog-shadow-policies-v1", "campaign_id": "SYNTHETIC-POLICY-CONTRACT",
            "panel_id": "SYNTHETIC-seed-11", "observation_mode": "single_seed", "seed_ids": [11],
            "candidates": [{"config_id": cid, "stratum": "memory" if cid.startswith("memory") else "language"} for cid in ids],
            "shortlist_size": 2, "random_seed": 20261210, "resource_unit": "training_loop_seconds",
            "prefix_milestones": [10, 20, 30, 40], "terminal_horizon": 100,
            "prefix_cutoff": 10, "halving_rungs": [{"milestone": 10, "survivors": 3}, {"milestone": 20, "survivors": 2}],
            "curve_cutoff": 40, "curve_form": "log_time", "diversity_cutoff": 10, "diversity_quotas": {"memory": 1},
            "ridge": {"status": "ranked_structural_support_only", "ranking": ids,
                      "decision_sha256": digest("SYNTHETIC ranking supplied by fixture; not real ridge authentication")}}


def synthetic_batch(manifest, index):
    milestone = manifest["prefix_milestones"][index]
    return [{"config_id": c["config_id"], "milestone": milestone,
             "training_seconds": milestone + 0.01, "training_targets": int(milestone * 100),
             "language_bpb": 2.0 + position * 0.2 - 0.1 * math.log(milestone)}
            for position, c in enumerate(manifest["candidates"])]
