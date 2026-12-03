"""Paired frozen-checkpoint intervention on the 010 correction panel."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch

from cog_goal_010 import diagnostic
from cog_goal_010.layer_routing import RoutedEventCOG

HERE = Path(__file__).resolve().parent
LABEL = "cog_original_layer_address"
OUTPUT = HERE / "routed_results"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_rows(path, label):
    records = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["model"] == label:
            key = row["condition"], row["delay"], row["template"], row["target_scope"]
            assert key not in records
            chosen = row["candidate_order"][row["payload_index"]]
            assert row["scope_correct"] == (chosen == row["target_scope"])
            assert row["joint_success"] == (row["action_index"] == 0 and row["scope_correct"])
            records[key] = row
    assert len(records) == 960
    return records


def matched_comparison():
    baseline = load_rows(HERE / "results/rows.jsonl", "cog_original")
    candidate = load_rows(OUTPUT / "rows.jsonl", LABEL)
    assert baseline.keys() == candidate.keys()
    grouped = defaultdict(list)
    for key in baseline:
        a, b = baseline[key], candidate[key]
        for field in ("candidate_order", "old_scope", "target_scope", "gap_sha256"):
            assert a[field] == b[field]
        if key[0] == "neural_only":
            assert a["action_features_sha256"] == b["action_features_sha256"]
        grouped[key[:2]].append((a, b))
    cells = []
    for (condition, delay), rows in sorted(grouped.items()):
        assert len(rows) == 96
        cell = dict(condition=condition, delay=delay, n=len(rows))
        for name in ("joint_success", "scope_correct"):
            cell[name] = dict(
                baseline=sum(a[name] for a, _ in rows),
                candidate=sum(b[name] for _, b in rows),
                gained=sum(b[name] and not a[name] for a, b in rows),
                lost=sum(a[name] and not b[name] for a, b in rows),
            )
        quartets = defaultdict(list)
        for a, b in rows:
            quartets[a["template"]].append((a, b))
        assert len(quartets) == 24 and all(len(q) == 4 for q in quartets.values())
        cell["all_four_scopes_correct"] = {
            "baseline": sum(all(a["scope_correct"] for a, _ in quartet) for quartet in quartets.values()),
            "candidate": sum(all(b["scope_correct"] for _, b in quartet) for quartet in quartets.values()),
        }
        cell["changed_scope_choice"] = sum(a["scope_chosen"] != b["scope_chosen"] for a, b in rows)
        cell["changed_action_choice"] = sum(a["action_index"] != b["action_index"] for a, b in rows)
        cell["changed_action_logits"] = sum(a["action_logits"] != b["action_logits"] for a, b in rows)
        cell["changed_payload_logits"] = sum(a["payload_logits"] != b["payload_logits"] for a, b in rows)
        cell["policy_receipts_current"] = {
            "baseline": sum(bool(a["correct_v2_policy_receipts"]) for a, _ in rows),
            "candidate": sum(bool(b["correct_v2_policy_receipts"]) for _, b in rows),
        }
        cells.append(cell)
    return cells


def main():
    design = json.loads((HERE / "EXECUTION_DESIGN.json").read_text())
    baseline_receipt = json.loads((HERE / "results/execution.json").read_text())
    assert baseline_receipt["source_sha256"] == design["source_sha256"] == sha(Path(diagnostic.__file__))
    assert baseline_receipt["sha256"] == sha(HERE / "results/rows.jsonl")
    assert baseline_receipt["checkpoints"]["cog_original"] == diagnostic.CHECKPOINTS["cog_original"][-1]
    torch.set_num_threads(baseline_receipt["threads"])
    torch.use_deterministic_algorithms(True)
    model = diagnostic.load_model("cog_original")
    variant = RoutedEventCOG(diagnostic.FEATURE_DIM, diagnostic.HEAD_SIZES, routing="layer_address")
    variant.load_state_dict(model.state_dict(), strict=True)
    variant.eval()
    # The evaluator records a checkpoint hash for each display name.
    with patch.dict(diagnostic.CHECKPOINTS, {LABEL: diagnostic.CHECKPOINTS["cog_original"]}):
        receipt = diagnostic.evaluate(
            {LABEL: variant}, baseline_receipt["delays"], baseline_receipt["templates"], OUTPUT,
            batch_templates=baseline_receipt["batch_templates"], chunk=baseline_receipt["chunk"],
        )
    assert receipt["rows"] == 960
    result = dict(
        cells=matched_comparison(),
        candidate_checkpoint_sha256=receipt["checkpoints"][LABEL],
        original_panel_sha256=baseline_receipt["sha256"], candidate_panel_sha256=receipt["sha256"],
        routed_model_source_sha256=sha(HERE / "layer_routing.py"),
        study_driver_sha256=sha(Path(diagnostic.__file__)), intervention_runner_sha256=sha(Path(__file__)),
        revised_weight_count=0, optimizer_updates=0,
    )
    (OUTPUT / "paired_comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
