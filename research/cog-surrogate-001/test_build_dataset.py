import copy
import json
import shutil

import pytest

from build_dataset import HERE, FEATURES, METRICS, RAW_MEMBER_HASHES, SEEDS, extract, verify_snapshot


def summary():
    return json.loads((HERE / "sources/search002/search-comparison.json").read_text())


def test_complete_cohort_preserves_reference_and_separate_regimes():
    data = extract(summary())
    rows = data["rows"]
    assert len(rows) == 51
    assert len({r["config_id"] for r in rows}) == 17
    assert sum(r["excluded_reason"] is None for r in rows) == 36
    assert sum(r["excluded_reason"] == "gqa_reference_only" for r in rows) == 3
    assert sum(r["excluded_reason"] == "different_training_regime" for r in rows) == 12
    for config in {r["config_id"] for r in rows}:
        assert sorted(r["seed"] for r in rows if r["config_id"] == config) == SEEDS


def test_features_are_static_and_unknown_execution_origin_is_preserved():
    data = extract(summary())
    for row in data["rows"]:
        assert list(row["features"]) == FEATURES
        assert set(row["labels"]) == set(METRICS)
        assert row["run_id_kind"] == "analysis_record_id_not_execution_run_id"
        assert row["actual_execution_run_id"] == ("46134170029" if row["config_id"] == "SS_native_native" else None)
    assert data["interpretation"]["candidate_promotion_authorized"] is False
    assert data["data_contract"]["official_test_accessed"] is False


def test_unapproved_future_observations_do_not_enter_features_or_labels():
    original = summary()
    contaminated = copy.deepcopy(original)
    contaminated["protected_test_sentinel"] = {"score": 987654321}
    for row in contaminated["results"]:
        row["training_seconds"] = [-999, 1e200, 0]
        row["trained_state_geometry"] = "SENTINEL_NEVER_ADMITTED"
        row["metrics"]["protected_accuracy"] = {"seedwise": [1, 1, 1], "mean": 1}
    assert extract(contaminated) == extract(original)


def test_changed_outcomes_do_not_change_static_features():
    original = summary()
    changed = copy.deepcopy(original)
    changed["results"][0]["metrics"]["language_bpb"] = {"seedwise": [9.0, 8.0, 7.0], "mean": 8.0}
    assert [r["features"] for r in extract(original)["rows"]] == [r["features"] for r in extract(changed)["rows"]]


@pytest.mark.parametrize("status", ["TEST", "UNKNOWN", None])
def test_unknown_or_protected_aggregate_role_is_rejected(status):
    data = summary()
    data["status"] = status
    with pytest.raises(ValueError, match="role"):
        extract(data)


@pytest.mark.parametrize("change", ["missing_arm", "duplicate_arm", "wrong_recipe", "missing_seed", "nonfinite", "bool_metric", "wrong_mean", "outside_fraction"])
def test_invalid_aggregate_contract_is_rejected(change):
    data = summary()
    row = data["results"][0]
    if change == "missing_arm":
        data["results"].pop()
    elif change == "duplicate_arm":
        data["results"][-1] = copy.deepcopy(row)
    elif change == "wrong_recipe":
        row["recipe"][3] = "random_mixed"
    elif change == "missing_seed":
        row["metrics"]["language_bpb"]["seedwise"].pop()
    elif change == "nonfinite":
        row["metrics"]["language_bpb"]["seedwise"][0] = float("nan")
    elif change == "bool_metric":
        row["metrics"]["language_bpb"]["seedwise"][0] = True
    elif change == "wrong_mean":
        row["metrics"]["language_bpb"]["mean"] = 999
    else:
        row["metrics"]["four_paired"] = {"seedwise": [2, 2, 2], "mean": 2}
    with pytest.raises(ValueError):
        extract(data)


def test_pinned_source_and_twelve_raw_members_are_verified():
    verified = verify_snapshot(HERE / "sources/search002")
    assert len(verified["checked_source_files"]) == 8
    assert len(verified["raw_member_sha256"]) == 12 == len(RAW_MEMBER_HASHES)
    assert len(verified["raw_spot_checks"]) == 3
    assert verified["all_51_checkpoint_replay_performed"] is False
    assert all(r["weights_loaded"] is False for r in verified["raw_spot_checks"])


@pytest.mark.parametrize("name", ["model.py", "search-comparison.json", "SS_native_native_9501_metrics.json", "RECOVERY_INDEX.json"])
def test_corrupted_bytes_are_rejected_before_parse(tmp_path, name):
    target = tmp_path / "source"
    shutil.copytree(HERE / "sources/search002", target)
    (target / name).write_bytes(b"invalid-json-and-changed-source")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_snapshot(target)


def test_coordinated_raw_metadata_edits_cannot_impersonate_pinned_receipts(tmp_path):
    target = tmp_path / "source"
    shutil.copytree(HERE / "sources/search002", target)
    for suffix in ("config.json", "result.json", "receipt.json"):
        path = target / ("SS_native_native_9501_" + suffix)
        data = json.loads(path.read_text())
        config = data if suffix == "config.json" else data["config"]
        config["run_id"] = "invented-execution-run"
        path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_snapshot(target)
