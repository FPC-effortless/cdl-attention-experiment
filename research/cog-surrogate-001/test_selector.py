import copy
import json
from pathlib import Path

import numpy as np
import pytest

from selector import (FEATURE_NAMES, HERE, METRICS, POLICY, ProtocolError, analyze,
                      choose, predict, prepare, standardize, validate_production_input)


def fixture_data(n=12):
    specs = {k: {"unit": unit, "direction": direction, "role": "development", "protected": False,
                 "protocol_id": "fixture/development"} for k, (unit, direction) in METRICS.items()}
    rows = []
    for i in range(n):
        for seed in (1, 2, 3):
            rows.append({"run_id": f"config{i:02d}/{seed}", "config_id": f"config{i:02d}", "seed": seed,
                         "family": "cog", "cohort_id": "fixture", "training_regime": "random_full",
                         "prediction_stage": "pre_run", "status": "completed", "excluded_reason": None,
                         "source": {"path": "fixture", "sha256": "a" * 64, "commit": "b" * 40},
                         "features": dict(zip(FEATURE_NAMES, [100 + i, i % 3, i % 2, i % 2, (i // 2) % 2])),
                         "labels": {"language_bpb": 1 + i / 100 + seed / 1000,
                                    "four_paired": 0.0, "eight_paired": 0.0, "revision": 0.0,
                                    "eight_long": i / 20, "reset": (n - i) / 20}})
    return {"schema_version": 1, "study_id": "fixture", "cohort_id": "fixture",
            "required_seeds": [1, 2, 3], "feature_names": list(FEATURE_NAMES), "metric_specs": specs,
            "data_contract": {"official_test_accessed": False}, "rows": rows}


def test_all_seed_rows_remain_together_in_complete_configurations():
    data = fixture_data()
    groups, refs, audit = prepare(data)
    assert len(groups) == 12 and not refs and len(audit) == 36
    assert all(g["seeds"] == [1, 2, 3] for g in groups)
    result = analyze(data)
    folds = result["metrics"]["language_bpb"]["folds"]
    assert len(folds) == 220
    assert all(len(f["train_config_ids"]) == 9 and len(f["heldout_config_ids"]) == 3
               and not set(f["train_config_ids"]) & set(f["heldout_config_ids"]) for f in folds)
    assert result["metrics"]["language_bpb"]["folds_are_independent"] is False


def test_reference_alias_is_preserved_and_never_becomes_training_group():
    data = fixture_data()
    for source in copy.deepcopy(data["rows"][:3]):
        source.update(run_id=f"GQA/{source['seed']}", config_id="GQA", family="gqa", excluded_reason="gqa_reference_only")
        data["rows"].append(source)
    result = analyze(data)
    assert result["accounting"]["reference_rows"] == 3
    assert result["accounting"]["primary_rows"] == 36
    assert result["references"][0]["config_id"] == "GQA"
    assert all(g["config_id"] != "GQA" for g in result["groups"])


@pytest.mark.parametrize("mutation", ["failed", "missing"])
def test_one_bad_seed_excludes_entire_configuration(mutation):
    data = fixture_data()
    if mutation == "failed":
        data["rows"][0]["status"] = "failed"
    else:
        data["rows"].pop(0)
    groups, _, audit = prepare(data)
    assert len(groups) == 11
    assert all(g["config_id"] != "config00" for g in groups)
    assert all(a["decision"] == "excluded" for a in audit if a["config_id"] == "config00")


def test_duplicate_seed_is_not_averaged_as_an_independent_fit():
    data = fixture_data()
    duplicate = copy.deepcopy(data["rows"][0])
    duplicate["run_id"] = "different-id-same-seed"
    data["rows"].append(duplicate)
    with pytest.raises(ProtocolError, match="duplicate configuration seed"):
        prepare(data)


@pytest.mark.parametrize("mutation", ["protected", "test_role", "test_access", "nonfinite", "future_feature", "different_cohort", "different_static_feature"])
def test_invalid_contract_or_future_feature_is_refused(mutation):
    data = fixture_data()
    if mutation == "protected": data["metric_specs"]["language_bpb"]["protected"] = True
    elif mutation == "test_role": data["metric_specs"]["language_bpb"]["role"] = "test"
    elif mutation == "test_access": data["data_contract"]["official_test_accessed"] = True
    elif mutation == "nonfinite": data["rows"][0]["labels"]["language_bpb"] = float("nan")
    elif mutation == "future_feature": data["rows"][0]["features"]["training_seconds"] = 1.0
    elif mutation == "different_cohort": data["rows"][0]["cohort_id"] = "other"
    elif mutation == "different_static_feature": data["rows"][0]["features"]["parameter_count"] += 1
    with pytest.raises(ProtocolError): prepare(data)


def test_constant_targets_have_no_selection_success_summary():
    result = analyze(fixture_data())
    for name in ("four_paired", "eight_paired", "revision"):
        item = result["metrics"][name]
        assert item["status"] == "constant_target_no_discrimination"
        assert item["constant_value"] == 0
        assert "summary" not in item and "folds" not in item


def test_scaling_uses_only_training_data_and_handles_constant_features():
    train, held = standardize(np.array([[0., 5.], [2., 5.]]), np.array([[100., 999.]]))
    assert np.array_equal(train, [[-1, 0], [1, 0]])
    assert np.array_equal(held, [[99, 994]])


def test_ridge_intercept_and_nearest_neighbor_equal_distance_averaging():
    predictions = predict(np.ones((3, 2)), np.array([1., 3., 5.]), np.ones((1, 2)))
    assert predictions["ridge"].tolist() == [3.0]
    assert predictions["nearest_neighbor"].tolist() == [3.0]
    assert choose(["z", "a", "b"], [2, 2, 3], "minimize") == (1, 2)
    assert choose(["z", "a", "b"], [2, 3, 3], "maximize") == (1, 2)


def test_heldout_labels_cannot_change_predictions_or_choices():
    data = fixture_data()
    before = analyze(data)["metrics"]["language_bpb"]["folds"][0]
    held = set(before["heldout_config_ids"])
    for row in data["rows"]:
        if row["config_id"] in held:
            row["labels"]["language_bpb"] = 9 - row["labels"]["language_bpb"]
    after = analyze(data)["metrics"]["language_bpb"]["folds"][0]
    for name in ("ridge", "nearest_neighbor", "smallest_parameter_count"):
        assert before["methods"][name]["selected_config_id"] == after["methods"][name]["selected_config_id"]
        if name != "smallest_parameter_count":
            assert before["methods"][name]["predictions"] == after["methods"][name]["predictions"]
    assert before["oracle_value"] != after["oracle_value"]


def test_exact_random_regret_and_maximizing_sign():
    result = analyze(fixture_data())
    language = result["metrics"]["language_bpb"]["folds"][0]
    assert language["oracle_value"] == pytest.approx(1.002)
    assert language["methods"]["uniform_random_exact"]["regret"] == pytest.approx(.01)
    reset = result["metrics"]["reset"]["folds"][0]
    assert reset["oracle_value"] == pytest.approx(.6)
    assert reset["methods"]["uniform_random_exact"]["regret"] == pytest.approx(.05)


def test_unselected_extra_metadata_is_not_an_acquisition_feature():
    data = fixture_data()
    before = analyze(data)
    for row in data["rows"]:
        row["training_seconds"] = 1e12
        row["trained_geometry"] = {"label_echo": row["labels"]["language_bpb"]}
    assert analyze(data) == before


def canonical_data():
    path = HERE / "evidence/normalized.json"
    if not path.exists(): pytest.skip("source reconstruction is not ready")
    return json.loads(path.read_text())


def test_canonical_production_input_is_admitted():
    assert validate_production_input(canonical_data())["canonical_input_verified"] is True


@pytest.mark.parametrize("mutation", ["budget", "protected", "test_flag", "foreign_hash", "label"])
def test_production_rejects_plausible_but_unauthorized_normalized_edits(mutation):
    data = canonical_data()
    if mutation == "budget": data["rows"][0]["training_budget"]["updates"] = 1
    elif mutation == "protected": data["metric_specs"]["language_bpb"]["protected"] = True
    elif mutation == "test_flag": data["data_contract"]["official_test_accessed"] = True
    elif mutation == "foreign_hash": data["rows"][0]["source"]["sha256"] = "f" * 64
    elif mutation == "label": data["rows"][0]["labels"]["language_bpb"] += .1
    with pytest.raises(ProtocolError): validate_production_input(data)


def test_reconstructed_language_results_match_recorded_numbers_without_tuning():
    result = analyze(canonical_data())
    expected = {"ridge": .004090796513521704, "nearest_neighbor": .007164133460497583,
                "smallest_parameter_count": .019808565008351188, "uniform_random_exact": .012174008409653747}
    assert POLICY["ridge_alpha"] == 10 and POLICY["hyperparameter_tuning"] is False
    for method, value in expected.items():
        assert result["metrics"]["language_bpb"]["summary"][method]["mean_regret"] == pytest.approx(value, abs=1e-12, rel=0)
