import copy
import hashlib
import json
import math

import pytest

import adjudicate
from adjudicate import joint_gate, load_frozen_selection, seed_adjudication


def gate_fixture():
    rows = []
    for config in ("NN_native_native", "candidate"):
        for seed in (1, 2, 3):
            rows.append({"config_id": config, "seed": seed, "status": "completed", "family": "cog",
                         "training_regime": "random_full", "excluded_reason": None,
                         "labels": {"language_bpb": 2.0 if config == "NN_native_native" else 2.05,
                                    "four_paired": .9, "eight_paired": .9, "revision": .9}})
    return {"required_seeds": [1, 2, 3], "rows": rows}


def test_inclusive_thresholds_pass_without_promoting():
    result = joint_gate(gate_fixture())
    assert result["primary_passing"] == 2
    assert result["candidate_promotion_authorized"] is False


@pytest.mark.parametrize("metric,value", [("revision", math.nextafter(.9, -math.inf)),
                                          ("language_bpb", math.nextafter(2.05, math.inf))])
def test_immediately_outside_threshold_fails_without_epsilon(metric, value):
    data = gate_fixture()
    data["rows"][3]["labels"][metric] = value
    assert joint_gate(data)["primary_passing"] == 1


def test_mean_above_threshold_does_not_rescue_one_failing_seed():
    data = gate_fixture()
    for row, value in zip(data["rows"][3:], [1., 1., .8]): row["labels"]["revision"] = value
    assert joint_gate(data)["primary_passing"] == 1


@pytest.mark.parametrize("mutation", ["missing_seed", "duplicate_seed", "unknown_seed", "missing_baseline",
                                     "missing_metric", "nonfinite", "failed", "out_of_range", "duplicate_required_seed"])
def test_incomplete_or_invalid_gate_input_fails_closed(mutation):
    data = gate_fixture()
    if mutation == "missing_seed": data["rows"].pop()
    elif mutation == "duplicate_seed": data["rows"].append(copy.deepcopy(data["rows"][0]))
    elif mutation == "unknown_seed": data["rows"][0]["seed"] = 99
    elif mutation == "missing_baseline": data["rows"] = data["rows"][3:]
    elif mutation == "missing_metric": del data["rows"][0]["labels"]["language_bpb"]
    elif mutation == "nonfinite": data["rows"][0]["labels"]["language_bpb"] = float("nan")
    elif mutation == "failed": data["rows"][0]["status"] = "failed"
    elif mutation == "out_of_range": data["rows"][0]["labels"]["revision"] = 1.1
    elif mutation == "duplicate_required_seed": data["required_seeds"] = [1, 1, 3]
    with pytest.raises(ValueError): joint_gate(data)


def seed_fixture():
    data = {"required_seeds": [1], "rows": [
        {"config_id": "a", "seed": 1, "excluded_reason": None, "labels": {"score": 1.}},
        {"config_id": "b", "seed": 1, "excluded_reason": None, "labels": {"score": 3.}},
    ]}
    choice = {"metrics": {"score": {"direction": "minimize", "unit": "fixture", "folds": [{
        "train_config_ids": ["x"], "heldout_config_ids": ["a", "b"],
        "methods": {"fixed": {"selected_config_id": "b"}, "uniform_random_exact": {}}}]}}}
    return data, choice


def test_seed_audit_preserves_frozen_choices_and_uses_seed_specific_oracle():
    data, choice = seed_fixture()
    before = copy.deepcopy(choice)
    result = seed_adjudication(data, choice)
    assert choice == before and result["choices_refit_or_changed"] is False
    assert result["metrics"]["score"]["seedwise_mean_regret"]["1"] == {"fixed": 2., "uniform_random_exact": 1.}


@pytest.mark.parametrize("mutation", ["duplicate", "nonfinite", "out_of_pool", "train_overlap"])
def test_seed_audit_rejects_invalid_records_or_choices(mutation):
    data, choice = seed_fixture()
    if mutation == "duplicate": data["rows"].append(copy.deepcopy(data["rows"][0]))
    elif mutation == "nonfinite": data["rows"][0]["labels"]["score"] = float("inf")
    elif mutation == "out_of_pool": choice["metrics"]["score"]["folds"][0]["methods"]["fixed"]["selected_config_id"] = "x"
    elif mutation == "train_overlap": choice["metrics"]["score"]["folds"][0]["train_config_ids"] = ["a"]
    with pytest.raises(ValueError): seed_adjudication(data, choice)


def test_exact_frozen_bytes_accepted_and_changed_in_pool_choice_refused(tmp_path, monkeypatch):
    _, choice = seed_fixture()
    choice["input_manifest_sha256"] = "a" * 64
    choice["selector_sha256"] = "b" * 64
    raw = json.dumps(choice, sort_keys=True).encode()
    monkeypatch.setattr(adjudicate, "FROZEN_SELECTOR_SHA256", hashlib.sha256(raw).hexdigest())
    path = tmp_path / "selected.json"
    path.write_bytes(raw)
    assert load_frozen_selection(path)[0] == choice
    choice["metrics"]["score"]["folds"][0]["methods"]["fixed"]["selected_config_id"] = "a"
    path.write_text(json.dumps(choice, sort_keys=True))
    with pytest.raises(ValueError, match="authenticated frozen"):
        load_frozen_selection(path)


def test_invalid_json_is_rejected_by_digest_before_parsing(tmp_path, monkeypatch):
    monkeypatch.setattr(adjudicate, "FROZEN_SELECTOR_SHA256", "a" * 64)
    path = tmp_path / "selected.json"
    path.write_bytes(b"not JSON")
    with pytest.raises(ValueError, match="authenticated frozen"):
        load_frozen_selection(path)
