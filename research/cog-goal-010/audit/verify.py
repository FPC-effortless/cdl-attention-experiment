"""Recompute the fixed correction panel from individual action predictions."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

DELAYS = (0, 64, 256, 1024, 4096)
CONDITIONS = ("neural_only", "own_store")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rows_from(path):
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    data = json.loads(path.read_text())
    return data if isinstance(data, list) else data["rows"]


def row_scope_list(row):
    return tuple(item[0] if isinstance(item, list) else item for item in row["candidate_order"])


def score(rows, templates, arms):
    expected_rows = len(arms) * len(templates) * 4 * len(DELAYS) * len(CONDITIONS)
    require(len(rows) == expected_rows, f"expected {expected_rows} rows, got {len(rows)}")
    indices = {}
    groups = defaultdict(list)
    all_candidates = defaultdict(set)
    all_old = defaultdict(set)
    neural_inputs = defaultdict(set)
    gaps = defaultdict(set)
    stateless_choices = defaultdict(set)
    for row in rows:
        group = row["model"], row["condition"], row["delay"]
        template = row["template"]
        revised = row["target_scope"]
        key = *group, template, revised
        require(key not in indices, f"duplicate {key}")
        require(template in templates and revised in range(4), f"invalid template/goal at {key}")
        require(group[0] in arms and group[1] in CONDITIONS and group[2] in DELAYS, f"invalid group {key}")
        indices[key] = row
        candidates = row_scope_list(row)
        require(sorted(candidates) == list(range(4)), f"invalid candidates at {key}")
        require(row["candidate_order_sha256"] == hashlib.sha256(bytes(candidates)).hexdigest(), f"candidate digest at {key}")
        require(len(row["action_logits"]) == 6 and len(row["payload_logits"]) == 4, f"logit width at {key}")
        for head in ("action", "payload"):
            logits = row[f"{head}_logits"]
            require(all(math.isfinite(x) for x in logits), f"nonfinite {head} logits at {key}")
            require(max(range(len(logits)), key=lambda i: logits[i]) == row[f"{head}_index"], f"argmax at {key}")
        gaps[(template, row["delay"])].add(row["gap_sha256"])
        if row["model"] == "mlp_original":
            stateless_choices[row["action_features_sha256"]].add((row["action_index"],row["payload_index"]))
        trace = row["read_trace"]
        require([t["request"] for t in trace] == list(range(5)), f"query order at {key}")
        received = []
        for turn in trace:
            rec = turn["receipt"]
            if rec is None:
                continue
            require(group[1] == "own_store" and turn["operation"] == 1, f"unexpected receipt at {key}")
            require(rec["field"] == turn["field"], f"field mismatch at {key}")
            if rec["found"] and rec["global_entity"] and rec["field"] == 0:
                received.append(rec)
        require(len(received) == row["policy_receipts"], f"policy count at {key}")
        require(sum(rec["payload"][0] == revised for rec in received) == row["correct_policy_receipts"], f"correct receipt count at {key}")
        choice = candidates[row["payload_index"]]
        require(choice == row["scope_chosen"], f"decoded scope at {key}")
        correct = choice == revised
        require(correct == row["scope_correct"], f"scope scoring at {key}")
        require((row["action_index"] == 0 and correct) == row["joint_success"], f"joint scoring at {key}")
        require(0 <= row["correct_policy_receipts"] <= row["policy_receipts"] <= 5, f"receipt count at {key}")
        if group[1] == "neural_only":
            require(row["policy_receipts"] == 0, f"policy receipt in neural-only condition at {key}")
            neural_inputs[template].add(row["action_features_sha256"])
        all_candidates[template].add(candidates)
        all_old[template].add(row["old_scope"])
        groups[group].append(row)
    require(all(len(v) == 1 for v in all_candidates.values()), "template candidate permutation changed")
    require(all(len(v) == 1 for v in all_old.values()), "initial scope differs within a template")
    require(all(len(v) == 1 for v in neural_inputs.values()), "neural-only final inputs vary across model, delay or target")
    require(all(len(vals) == 1 for vals in gaps.values()), "gap observations differ across models, scopes, conditions")
    require(all(len(vals) == 1 for vals in stateless_choices.values()), "stateless model exhibits inconsistent choices on identical inputs")
    controls = json.loads((Path(__file__).parent/"rule_controls.json").read_text())
    for (template, delay), vals in gaps.items():
        require(vals == {controls["gap_digests"][str(template)][str(delay)]}, f"gap bytes differ from independent rule check for {template}, {delay}")
    summaries = []
    for (model, condition, delay), group_rows in sorted(groups.items()):
        quartets = defaultdict(list)
        for row in group_rows:
            quartets[row["template"]].append(row)
        distinct_hist = Counter()
        full = accepted = current_ceiling = 0
        for quartet in quartets.values():
            require(len(quartet) == 4, "quartet incomplete")
            distinct_hist[len({r["scope_chosen"] for r in quartet})] += 1
            full += all(r["scope_correct"] for r in quartet)
            accepted += all(r["joint_success"] for r in quartet)
            same_input = defaultdict(Counter)
            for r in quartet:
                same_input[r["action_features_sha256"]][r["target_scope"]] += 1
            current_ceiling += sum(max(labels.values()) for labels in same_input.values())
        changed = [r for r in group_rows if r["old_scope"] != r["target_scope"]]
        repeated = [r for r in group_rows if r["old_scope"] == r["target_scope"]]
        correct_receipt = [r for r in group_rows if r["correct_policy_receipts"]]
        summaries.append({
            "model": model, "condition": condition, "delay": delay, "n": len(group_rows),
            "scope": sum(r["scope_correct"] for r in group_rows),
            "accepted": sum(r["joint_success"] for r in group_rows),
            "attempted_start": sum(r["action_index"] == 0 for r in group_rows),
            "correct_changed": sum(r["scope_correct"] for r in changed), "changed_n": len(changed),
            "correct_repeat": sum(r["scope_correct"] for r in repeated), "repeat_n": len(repeated),
            "correct_receipt_n": len(correct_receipt),
            "correct_scope_given_correct_receipt": sum(r["scope_correct"] for r in correct_receipt),
            "current_observation_upper_count": current_ceiling,
            "all_four_scope_correct": full, "all_four_starts_accepted": accepted,
            "distinct_outputs_histogram": dict(sorted(distinct_hist.items())),
        })
    return summaries


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--arms", required=True, nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = [r for p in args.paths for r in rows_from(p)]
    templates = {r["template"] for r in rows}
    require(len(templates) == 24, f"expected 24 templates, got {len(templates)}")
    require(set(args.arms) == {"cog_original","cog_balanced","gru_original","gru_balanced","mlp_original"}, "four recurrent fits and trained stateless control required")
    summaries = score(rows, templates, set(args.arms))
    histogram = Counter(c["scope"] for c in summaries)
    constant = sum(c["distinct_outputs_histogram"].get(1, 0) for c in summaries)
    require(histogram == {24: 49, 23: 1} and constant == 1199, "audit prose scope or quartet total differs")
    require(all(c["current_observation_upper_count"] == 24 for c in summaries), "audit action-observation ceiling differs")
    require(all(c["all_four_scope_correct"] == 0 for c in summaries), "audit all-four result differs")
    exception = sorted((r["target_scope"],r["scope_chosen"]) for r in rows
                       if (r["model"],r["condition"],r["delay"],r["template"]) == ("cog_original","own_store",256,0))
    require(exception == [(0,3),(1,3),(2,3),(3,0)], "audit exception differs")
    args.output.write_text(json.dumps({
        "verified": True, "rows": len(rows), "template_count": len(templates),
        "unique_model_template_goal_instances": len(args.arms) * len(templates) * 4,
        "input_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in args.paths},
        "cells": summaries,
    }, indent=2) + "\n")
    print(f"Passed {len(rows)} rows, {len(summaries)} cells, {len(templates)} counterfactual templates.")


if __name__ == "__main__":
    main()
