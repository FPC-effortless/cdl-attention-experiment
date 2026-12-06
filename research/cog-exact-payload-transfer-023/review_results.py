"""Independent post-run audit of preserved TRAIN/DEV results; no fitting.

Added after the diagnostic run, not part of its prospective source manifest.
Recomputes metrics from stored predictions, reproduces existing input tapes,
checks the selection barrier, and independently transports saved trace keys.
It never generates a TEST split or opens a new evaluation panel.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import importlib.util
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "cog-query-supervision-021"
SEEDS = (10007, 10009, 10037)
PANELS = {
    "historical": ("dev", 300001, 128),
    "fit": ("train", 0, 2048),
    "anchors": ("train", 4300001, 128),
    "calibration": ("dev", 1300001, 256),
    "validation": ("dev", 2300001, 256),
    "retention": ("dev", 3300001, 256),
}
REPAIRS = ("native_o4", "native_protected", "matrix_o4", "matrix_protected")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def recompute(predictions, targets):
    pred, gold = torch.tensor(predictions), torch.tensor(targets)
    right = pred.eq(gold)
    pairs = right.all(-1)
    strict = pairs.all(0)
    return {
        "base_pairs": int(pairs[0].sum()),
        "all_view_pairs": int(pairs.sum()),
        "individual_correct": int(right.sum()),
        "strict_complete": int(strict.sum()),
        "per_view_pairs": pairs.sum(1).tolist(),
        "strict_correct": strict.tolist(),
        "pair_correct": pairs.tolist(),
    }, pred, right, pairs, strict


def main(run):
    torch.set_num_threads(1)
    started, seal, verification, audit, outcomes, historical = [load(run / name) for name in (
        "RUN_STARTED.json", "SELECTION_SEAL.json", "VERIFICATION.json", "INPUT_AUDIT.json",
        "OUTCOMES.json", "HISTORICAL_REPLAY.json")]
    checks = []

    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        checks.append(name)

    check("seal_digest_matches_verification", digest(run / "SELECTION_SEAL.json") == verification["selection_seal_sha256"])
    check("source_maps_identical_at_start_and_seal", started["sources"] == seal["sources"])
    check("all_run_sources_still_match_recorded_hashes", all(digest(HERE / name) == value for name, value in started["sources"].items()))
    check("three_seeds_in_selection_seal", sorted(map(int, seal["selections"])) == list(SEEDS))
    check("selection_receipt_excludes_validation_and_retention", all(row["panel"] in {"historical", "fit", "anchors", "calibration"} for row in seal["input_audit_at_selection"]["panels"]))
    check("selection_occurs_after_start", started["utc"] <= seal["utc"])
    check("allowed_splits_only", audit["allowed_splits"] == ["train", "dev"] and not audit["protected_test_generated_or_evaluated"])
    check("original_weights_and_run_sources_unchanged_receipt", verification["original_model_tensors_unchanged"] and verification["all_sources_unchanged_during_run"])

    # Import only the unchanged data generator; guard every actual split call.
    spec = importlib.util.spec_from_file_location("review_data021", PARENT / "data.py")
    data = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = data
    spec.loader.exec_module(data)
    original_canonical = data.canonical_split

    def guarded_split(split):
        if split not in {"train", "dev"}:
            raise AssertionError("review attempted protected split access")
        return original_canonical(split)

    data.canonical_split = guarded_split
    tapes, seen_inputs, seen_families, panel_labels = {}, {}, {}, defaultdict(dict)
    for row in audit["panels"]:
        seed, panel, n, view = row["seed"], row["panel"], row["records"], row["view"]
        identity = (seed, panel, n, view)
        check(f"declared_panel_{len(checks)}", seed in SEEDS and panel in PANELS and n in (8, 16) and view in range(5))
        if panel in {"fit", "anchors"}:
            check(f"training_length_{len(checks)}", n == 8)
        if identity not in tapes:
            split, offset, count = PANELS[panel]
            batch = data.make_family_batch(seed + offset, count, n, split, view)
            namespace = (seed, panel, n)
            tape = hashlib.sha256()
            duplicates, unique = 0, set()
            for k, v, q, fid in zip(batch.k.tolist(), batch.v.tolist(), batch.tokens.tolist(), batch.family_ids):
                raw = bytes((len(k), *k, *v, *q))
                token = hashlib.sha256(raw).hexdigest()
                tape.update(raw)
                if token in seen_inputs:
                    check(f"input_disjoint_{len(checks)}", seen_inputs[token] == namespace)
                if fid in seen_families:
                    # One base family intentionally appears in all five views.
                    if seen_families[fid] != namespace:
                        raise AssertionError("cross-panel family overlap")
                seen_inputs[token], seen_families[fid] = namespace, namespace
                duplicates += token in unique
                unique.add(token)
            tapes[identity] = (tape.hexdigest(), count, duplicates)
            if panel in {"historical", "validation", "retention"}:
                panel_labels[(seed, panel, n)][view] = batch.values.tolist()
        expected = tapes[identity]
        check(f"input_tape_{seed}_{panel}_{n}_{view}", (row["input_sha256"], row["rows"], row["within_view_duplicates"]) == expected)
    check("input_unique_counts", len(seen_inputs) == audit["distinct_input_hashes"])
    check("family_unique_counts", len(seen_families) == audit["distinct_family_ids"])
    check("reported_zero_cross_panel_collisions", audit["cross_panel_input_collisions"] == audit["cross_panel_family_collisions"] == 0)

    panels = {}
    metric_fields = ("base_pairs", "all_view_pairs", "individual_correct", "strict_complete", "per_view_pairs", "strict_correct", "pair_correct")
    recomputed_rows = 0
    for seed in SEEDS:
        for panel in ("historical", "validation", "retention"):
            for n in (8, 16):
                source = historical[str(seed)][str(n)] if panel == "historical" else outcomes[str(seed)][panel][str(n)]
                labels = [panel_labels[(seed, panel, n)][view] for view in range(5)]
                if panel != "historical":
                    check(f"saved_targets_{seed}_{panel}_{n}", labels == source["targets"])
                local = {}
                for arm, saved in source["arms"].items():
                    metrics, pred, correct, pairs, strict = recompute(saved["predictions"], labels)
                    check(f"outcome_metrics_{seed}_{panel}_{n}_{arm}", all(metrics[key] == saved[key] for key in metric_fields))
                    local[arm] = {"metrics": metrics, "pred": pred, "correct": correct, "pairs": pairs, "strict": strict}
                    recomputed_rows += pred.shape[0] * pred.shape[1]
                for arm, saved in source["arms"].items():
                    if "retention_vs_native" not in saved:
                        continue
                    base, result = local["native"], local[arm]
                    retained = {
                        "all_request_prediction_agreement": int(result["pred"].eq(base["pred"]).all(-1).sum()),
                        "native_correct_requests": int(base["pairs"].sum()),
                        "native_correct_to_wrong_requests": int((base["pairs"] & ~result["pairs"]).sum()),
                        "native_wrong_to_correct_requests": int((~base["pairs"] & result["pairs"]).sum()),
                        "native_correct_families": int(base["strict"].sum()),
                        "native_correct_to_wrong_families": int((base["strict"] & ~result["strict"]).sum()),
                        "native_wrong_to_correct_families": int((~base["strict"] & result["strict"]).sum()),
                    }
                    check(f"retention_metrics_{seed}_{panel}_{n}_{arm}", all(saved["retention_vs_native"][k] == v for k, v in retained.items()))
                panels[(seed, panel, n)] = local
    historical_counts = {str(n): sum(panels[(s, "historical", n)]["native"]["metrics"]["strict_complete"] for s in SEEDS) for n in (8, 16)}
    check("historical_native_reproduction", historical_counts == {"8": 329, "16": 184})

    selected, protection = {}, []
    for seed in SEEDS:
        calibration = load(run / f"CALIBRATION_seed{seed}.json")
        check(f"calibration_receipt_sealed_{seed}", calibration["result"] == seal["selections"][str(seed)])
        grouped = defaultdict(list)
        for candidate in calibration["candidates"]:
            grouped[candidate["arm"]].append(candidate)
        check(f"candidate_grid_size_{seed}", len(calibration["candidates"]) == 48)
        for arm, candidates in grouped.items():
            def rank(candidate):
                values = candidate["calibration"].values()
                return (sum(v["strict_complete"] for v in values), sum(v["all_view_pairs"] for v in values), -candidate["alpha"], candidate["gamma"])
            chosen = max(candidates, key=rank)
            check(f"selection_recomputed_{seed}_{arm}", chosen == calibration["result"]["selections"][arm])
            selected[f"{seed}:{arm}"] = {"gamma": chosen["gamma"], "alpha": chosen["alpha"]}
        result = calibration["result"]
        check(f"repair_file_hash_{seed}", digest(run / result["repair_file"]) == result["repair_sha256"])
        tensors = torch.load(run / result["repair_file"], weights_only=True, map_location="cpu")
        for arm, receipt in result["update_receipts"].items():
            actual = hashlib.sha256(tensors["updates"][arm].contiguous().numpy().tobytes()).hexdigest()
            check(f"repair_tensor_hash_{seed}_{arm}", actual == receipt["delta_sha256"])
            if "protection" in receipt:
                p = receipt["protection"]
                check(f"protection_numerical_gate_{seed}_{arm}", p["protection_pass"] and p["fp32_anchor_logit_change_max_abs"] <= 2e-5)
                protection.append({"seed": seed, "arm": arm, "rank": p["protected_rank"], "free_dimension": p["free_dimension"], "fp64_delta_Q_max_abs": p["fp64_delta_Q_max_abs"], "fp32_anchor_logit_change_max_abs": p["fp32_anchor_logit_change_max_abs"]})

    aggregate, promotion, retention = {}, {}, {}
    for panel in ("validation", "retention"):
        aggregate[panel] = {}
        for n in (8, 16):
            aggregate[panel][str(n)] = {}
            arms = panels[(SEEDS[0], panel, n)]
            for arm in arms:
                counts = [panels[(seed, panel, n)][arm]["metrics"]["strict_complete"] for seed in SEEDS]
                aggregate[panel][str(n)][arm] = {"by_seed": counts, "total": sum(counts), "families": 768, "percent": 100 * sum(counts) / 768}
    for arm in REPAIRS:
        per_seed = []
        for seed in SEEDS:
            diffs = {}
            for panel, n in (("validation", 16), ("validation", 8), ("retention", 8)):
                local = panels[(seed, panel, n)]
                diffs[f"{panel}{n}_gain_pp"] = 100 * (local[arm]["metrics"]["strict_complete"] - local["native"]["metrics"]["strict_complete"]) / 256
            passed = diffs["validation16_gain_pp"] >= 5 and diffs["validation8_gain_pp"] >= -1 and diffs["retention8_gain_pp"] >= -1
            per_seed.append({"seed": seed, **diffs, "accuracy_gate_pass": passed})
        promotion[arm] = {"by_seed": per_seed, "all_seeds_pass": all(x["accuracy_gate_pass"] for x in per_seed)}
        retention[arm] = {}
        for n in (8, 16):
            rows = [outcomes[str(s)]["retention"][str(n)]["arms"][arm]["retention_vs_native"] for s in SEEDS]
            retention[arm][str(n)] = {name: sum(r[name] for r in rows) for name in rows[0] if name != "max_abs_logit_change"}
    check("no_deployable_repair_passes_scale_gate", not any(v["all_seeds_pass"] for v in promotion.values()))
    for seed in SEEDS:
        for panel in ("validation", "retention"):
            for n in (8, 16):
                local = panels[(seed, panel, n)]
                check(f"full_protection_native_same_predictions_{seed}_{panel}_{n}", torch.equal(local["native"]["pred"], local["native_full_protection"]["pred"]))
                check(f"full_protection_matrix_same_predictions_{seed}_{panel}_{n}", torch.equal(local["matrix_no_query"]["pred"], local["matrix_full_protection"]["pred"]))

    # Match every transfer row's correctness flag to independently rescored outputs.
    with gzip.open(run / "TRANSFER_ROWS.csv.gz", "rt", newline="") as handle:
        transfer = list(csv.DictReader(handle))
    check("transfer_row_count", len(transfer) == 38400)
    transfer_by_key = {}
    for row in transfer:
        seed, n, view, role = (int(row[k]) for k in ("seed", "records", "view", "role"))
        family_index = int(row["family_id"].rsplit(":", 1)[1])
        expected = int(panels[(seed, row["panel"], n)]["native"]["correct"][view, family_index, role])
        if int(row["answer_correct"]) != expected:
            raise AssertionError("transfer correctness flag mismatch")
        transfer_by_key[(seed, row["panel"], n, view, family_index, role)] = row
    checks.append("all_transfer_correctness_flags_recomputed")

    # Independent explicit forward transport for the preserved illustrative traces.
    trace_error, coefficient_error, trace_requests = 0., 0., 0
    for path in sorted(run.glob("trace_*.pt")):
        _, seed_text, panel, n_text = path.stem.split("_")
        seed, n = int(seed_text), int(n_text)
        trace = torch.load(path, weights_only=True, map_location="cpu")
        keys, values, beta, reads = [trace[k].double() for k in ("keys", "payloads", "betas", "reads")]
        memory = trace["initial_memory"].double().clone()
        for i in range(keys.shape[1]):
            # Dense matrix form is independent of the implemented backward algorithm.
            A = torch.eye(keys.shape[-1]).double()[None] - beta[:, i, :, None] * keys[:, i, :, None] * keys[:, i, None, :]
            memory = torch.bmm(A, memory) + beta[:, i, :, None] * keys[:, i, :, None] * values[:, i, None, :]
        messages = torch.einsum("brk,bkv->brv", reads, memory)
        trace_error = max(trace_error, float((messages - trace["native_message"].double()).abs().max()))
        for b in range(keys.shape[0]):
            for role in range(2):
                i = int(trace["contributors"][b, role])
                transported = keys[b, i].clone()
                for j in range(i + 1, keys.shape[1]):
                    A = torch.eye(keys.shape[-1]).double() - beta[b, j] * torch.outer(keys[b, j], keys[b, j])
                    transported = A @ transported
                c = float(beta[b, i] * (reads[b, role] @ transported))
                recorded = float(transfer_by_key[(seed, panel, n, 0, b, role)]["selected_coefficient"])
                coefficient_error = max(coefficient_error, abs(c - recorded))
        trace_requests += keys.shape[0]
    check("independent_dense_reconstruction_tolerance", trace_error <= 2e-5)
    check("independent_forward_selected_coefficients", coefficient_error <= 1e-12)

    files = ["RUN_STARTED.json", "SELECTION_SEAL.json", "VERIFICATION.json", "INPUT_AUDIT.json", "OUTCOMES.json", "HISTORICAL_REPLAY.json", "TRANSFER_ROWS.csv.gz"]
    report = {
        "schema": "cog_exact_payload_023.independent_result_review.v1",
        "status": "PASS_ARTIFACT_AND_ARITHMETIC_REVIEW",
        "review_scope": "Independent static source review, actual-input tape replay, raw-prediction rescoring, selection/retention/gate arithmetic, and dense saved-trace reconstruction; no new model training or new evaluation panels.",
        "protected_test_generated_or_evaluated": False,
        "review_script_added_after_run": True,
        "review_script_sha256": digest(__file__),
        "reviewed_file_sha256": {name: digest(run / name) for name in files},
        "checks_passed": len(checks), "checks": checks,
        "recomputed_ordered_pair_prediction_rows": recomputed_rows,
        "historical_native_strict": historical_counts,
        "aggregate_strict": aggregate, "selections": selected,
        "promotion": promotion, "retention_regressions": retention,
        "protection": protection,
        "source_reconstruction_errors": verification["max_errors_and_counts"],
        "independent_saved_trace_reconstruction": {"requests": trace_requests, "max_absolute_message_error": trace_error, "max_absolute_selected_coefficient_difference": coefficient_error},
    }
    target = run / "INDEPENDENT_RESULT_REVIEW.json"
    target.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"status": report["status"], "checks": len(checks), "rescored_pair_rows": recomputed_rows, "historical": historical_counts, "independent_trace": report["independent_saved_trace_reconstruction"], "promotion": {a: r["all_seeds_pass"] for a, r in promotion.items()}}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    main(parser.parse_args().run.resolve())
