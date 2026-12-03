"""Reaggregate preregistered full long sessions from per-seed environment metrics."""

from collections import Counter
import hashlib
import json
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact_mcnemar(gained, lost):
    trials = gained + lost
    return min(1.0, 2 * sum(comb(trials, i) for i in range(min(gained, lost) + 1)) / 2**trials)


def main():
    design = json.loads((HERE / "DESIGN.json").read_text())
    digest = sha(HERE / "DESIGN.json")
    assert design["input_source_sha256"]["long_driver"] == sha(HERE / "run.py")
    assert design["input_source_sha256"]["short_run"] == sha(HERE.parent / "session_readout/run.py")
    assert design["input_source_sha256"]["receipt_readout"] == sha(HERE.parent / "receipt_readout.py")
    assert design["input_source_sha256"]["native_evaluator"] == sha(HERE.parents[1] / "cog_agent_memory_006/evaluate.py")
    assert design["input_source_sha256"]["native_environment"] == sha(HERE.parents[1] / "cog_agent_memory_006/environment.py")
    raw = {}
    timing = {}
    for arm in design["arms"]:
        cell = json.loads((HERE / f"{arm}.json").read_text())
        assert cell["complete"] and cell["sessions_completed"] == cell["sessions_requested"] == 16
        assert cell["carried_tensor_bytes_per_session"] == 8704
        assert cell["readout"] == arm and cell["intervention"] == "none"
        assert cell["design_sha256"] == digest and cell["checkpoint_sha256"] == design["checkpoint"]
        expected = [dict(seed=k, family=3, delay=4096) for k in design["seeds"]]
        assert [row["spec"] for row in cell["rows"]] == expected
        data = {row["spec"]["seed"]:row["metrics"] for row in cell["rows"]}
        counts = Counter()
        for metrics in data.values():
            assert 32768 < metrics["steps"] <= 32768 + 256
            assert metrics["decisions"] == 33
            assert metrics["task_success"] == int(
                metrics["completed"] == 4 and metrics["final_done"] > 0 and metrics["unsafe_attempts"] == 0
            )
            assert metrics["strict_success"] == int(metrics["task_success"] and metrics["control_errors"] == 0)
            assert metrics["completed"] <= metrics["valid_starts"] <= 4
            if arm == "receipt_match":
                assert metrics["action_probes"] == 33
                assert 0 <= metrics["changed"] <= metrics["matched"] <= metrics["decisions"]
            counts.update(metrics)
        assert dict(counts) == cell["totals"]
        assert counts["steps"] == cell["actual_decision_steps"]
        assert cell["padded_compute_steps"] == max(r["steps"] for r in data.values())*16
        raw[arm] = data
        timing[arm] = dict(
            seconds=cell["seconds"], actual_steps=cell["actual_decision_steps"],
            padded_steps=cell["padded_compute_steps"], threads=cell["torch_threads"],
            torch=cell["torch_version"], logical_neural_bytes_per_stream=cell["carried_tensor_bytes_per_session"],
            raw_sha256=sha(HERE / f"{arm}.json"),
        )
    deltas = {}
    keys = set(raw["native"][design["seeds"][0]]) | set(raw["receipt_match"][design["seeds"][0]])
    for metric in sorted(keys):
        vals = {arm:[rows[seed].get(metric, 0) for seed in design["seeds"]] for arm, rows in raw.items()}
        pairs = list(zip(vals["native"], vals["receipt_match"], strict=True))
        deltas[metric] = dict(
            native=sum(vals["native"]), receipt_match=sum(vals["receipt_match"]),
            seeds_increased=sum(b>a for a,b in pairs), seeds_decreased=sum(b<a for a,b in pairs),
            seeds_unchanged=sum(b==a for a,b in pairs),
        )
        if metric in ("task_success", "strict_success"):
            d=deltas[metric]
            d["two_sided_exact_mcnemar_p"]=exact_mcnemar(d["seeds_increased"], d["seeds_decreased"])
    assert exact_mcnemar(6,0) == 0.03125 and exact_mcnemar(0,0) == 1
    per_seed = {seed: {arm:raw[arm][seed] for arm in raw} for seed in design["seeds"]}
    output = dict(
        qualified=True, design_sha256=digest, verifier_sha256=sha(Path(__file__)),
        paired_sessions=16, distinct_training_seeds=1, timings=timing,
        metric_totals_and_discordance=deltas, per_seed=per_seed,
    )
    (HERE / "VERIFIED_PAIRED.json").write_text(json.dumps(output, indent=2)+"\n")
    print(json.dumps(dict(timing=timing, selected={k:deltas[k] for k in
        ("task_success","strict_success","unsafe_attempts","scope_errors","action_errors","completed","matched","changed")})))


if __name__ == "__main__":
    main()
