"""Boundary and mathematical tests for the reconstructed continuation diagnostic."""
import copy
import json
import math

import pytest

import continuation as c


@pytest.fixture
def panel():
    return json.loads((c.HERE / "sources/walsh002/gpu_equal_time.json").read_bytes())


def test_pinned_production_receipt_reconstructs_reported_outcomes():
    result = c.analyze_file(c.HERE / "sources/walsh002/gpu_equal_time.json")
    assert result["source"]["raw_bytes"] == 328080
    assert len(result["per_seed"]) == 12
    assert result["excluded_incomplete_panel"]["admitted_to_terminal_analysis"] is False
    for summary in result["descriptive_summaries"]:
        assert summary["seeds_retaining_an_endpoint_winner"] == 3
        assert summary["mean_shortlist_regret_bpb"] == 0
        random_expected = 1.0264809072735714 if summary["shortlist_size"] == 1 else 0.7050590686327124
        assert summary["mean_exact_random_regret_bpb"] == pytest.approx(random_expected, abs=1e-12)
        assert summary["nominal_schedule"]["prospectively_executed"] is False
        assert summary["nominal_schedule"]["total_runtime_savings"] is None
    costs = result["archived_full_panel_accounting"]
    assert costs["training_seconds"] == pytest.approx(901.1407239170157, abs=1e-9)
    assert costs["local_fit_wall_seconds"] == pytest.approx(996.5417133259998, abs=1e-9)


def test_endpoint_changes_cannot_change_prefix_choices(panel):
    before = c.analyze_payload(panel)
    altered = copy.deepcopy(panel)
    for fit in altered["results"]:
        fit["observations"][-1]["validation"]["bpb"] = 0.01 if fit["arm"] == "band" else 10.0
    after = c.analyze_payload(altered)
    assert [r["selected_by_prefix"] for r in before["per_seed"]] == [r["selected_by_prefix"] for r in after["per_seed"]]
    assert all(r["shortlist_regret_bpb"] > 0 for r in after["per_seed"])


def test_prefix_ties_follow_fixed_arm_order():
    values = dict.fromkeys(reversed(c.ARMS), 1.0)
    assert c.prefix_top_k(values, 2) == ["native", "walsh"]


def test_exact_random_shortlist_enumerates_without_replacement():
    result = c.exact_random_shortlist({"a": 1.0, "b": 3.0, "c": 6.0}, 2)
    assert result["combinations"] == 3
    assert result["expected_regret_bpb"] == pytest.approx(2/3)
    assert result["probability_retaining_an_endpoint_winner"] == pytest.approx(2/3)


@pytest.mark.parametrize("prefix,k,expected", [(15.0, 1, 120.0), (15.0, 2, 165.0), (30.0, 1, 180.0), (30.0, 2, 210.0)])
def test_nominal_schedule_charges_every_prefix(prefix, k, expected):
    result = c.nominal_schedule(prefix, k)
    assert result["hypothetical_training_seconds"] == expected
    assert result["all_five_prefix_seconds"] == 5 * prefix
    assert result["all_five_to_60_training_seconds"] == 300


@pytest.mark.parametrize("flag", [True, None])
def test_protected_or_missing_role_rejected(panel, flag):
    panel["results"][0]["test_accessed"] = flag
    with pytest.raises(ValueError, match="TEST"):
        c.analyze_payload(panel)


def test_incomplete_fit_rejected(panel):
    panel["results"][0]["status"] = "paused"
    with pytest.raises(ValueError, match="complete"):
        c.validate_payload(panel)


def test_duplicate_seed_rejected(panel):
    panel["results"][-1] = copy.deepcopy(panel["results"][0])
    with pytest.raises(ValueError, match="duplicate"):
        c.validate_payload(panel)


def test_shortened_validation_rejected(panel):
    panel["results"][0]["observations"][0]["validation"]["targets"] -= 1
    with pytest.raises(ValueError, match="coverage"):
        c.validate_payload(panel)


def test_wrong_split_rejected(panel):
    panel["results"][0]["dataset"]["splits"]["test"] = {"bytes": 100}
    with pytest.raises(ValueError, match="split"):
        c.validate_payload(panel)


def test_invalid_budget_crossing_rejected(panel):
    panel["results"][0]["observations"][0]["last_update_started_seconds"] = 15.1
    with pytest.raises(ValueError, match="cross"):
        c.validate_payload(panel)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1.0, True])
def test_invalid_prefix_values_rejected(value):
    values = dict.fromkeys(c.ARMS, 1.0)
    values["native"] = value
    with pytest.raises(ValueError):
        c.prefix_top_k(values, 1)


def test_preparse_hash_guard_and_altered_labels_rejected(tmp_path, panel):
    path = tmp_path / "forged.json"
    path.write_bytes(b"not-json")
    with pytest.raises(ValueError, match="hash mismatch"):
        c.analyze_file(path)
    panel["results"][0]["observations"][0]["validation"]["bpb"] += 0.2
    path.write_text(json.dumps(panel))
    with pytest.raises(ValueError, match="hash mismatch"):
        c.analyze_file(path)


def test_identity_digest_checked(panel):
    panel["results"][0]["identity_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="identity digest"):
        c.validate_payload(panel)
