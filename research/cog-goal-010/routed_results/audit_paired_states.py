"""Check the old and altered controller states and score vectors from recorded rows."""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def indexed(path, name, sha):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
    rows = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["model"] == name:
            key = row["condition"], row["delay"], row["template"], row["target_scope"]
            assert key not in rows
            rows[key] = row
    return rows


def main():
    previous = json.loads((HERE / "paired_comparison.json").read_text())
    original = indexed(HERE.parent / "results/rows.jsonl", "cog_original", previous["original_panel_sha256"])
    candidate = indexed(HERE / "rows.jsonl", "cog_original_layer_address", previous["candidate_panel_sha256"])
    assert original.keys() == candidate.keys() and len(original) == 960
    cells = []
    for condition, delay in sorted({key[:2] for key in original}):
        keys = [key for key in original if key[:2] == (condition, delay)]
        row = dict(condition=condition, delay=delay, count=len(keys))
        for field in ("action_logits", "payload_logits", "read_trace", "action_features_sha256"):
            row[f"changed_{field}"] = sum(original[k][field] != candidate[k][field] for k in keys)
        row["changed_final_state_sha256"] = sum(
            original[key]["final_state"]["sha256"] != candidate[key]["final_state"]["sha256"] for key in keys
        )
        cells.append(row)
    (HERE / "STATE_PAIR_AUDIT.json").write_text(json.dumps(cells, indent=2) + "\n")


if __name__ == "__main__":
    main()
