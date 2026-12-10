"""Append-only offline replay journal with independently retained head digests.

This is a retrospective/synthetic recorder, not a pre-training attestation. The
pure policy engine can inform a future qualified shadow integration; this module
cannot turn archived observations into a prospective experiment or launch work.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path

import outcomes
import policies
from vendor import selector003


PROVENANCE_KEYS = {"evidence_class", "data_role", "source_sha256", "source_description"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _code_hashes():
    root = Path(__file__).parent
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in ("journal.py", "policies.py", "outcomes.py", "vendor/selector003.py")}


def _store(directory, record):
    raw = policies.canonical_bytes(record)
    with (Path(directory) / f"event_{record['index']:04d}.json").open("xb") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    return {"schema": "cog-offline-journal-head-v1", "index": record["index"],
            "head_sha256": hashlib.sha256(raw).hexdigest(), "contract_sha256": record["contract_sha256"],
            "external_timestamp_attested": False, "prospective_commitment": False}


def _record(index, kind, previous, contract_sha, state, payload):
    return {"schema": "cog-offline-journal-event-v1", "index": index, "kind": kind,
            "created_at_utc": datetime.now(timezone.utc).isoformat(), "previous_sha256": previous,
            "contract_sha256": contract_sha, "component_sha256": _code_hashes(),
            "state": state, "payload": payload,
            "actual_early_stopping_enabled": False, "budget_credit_fraction": 0.0,
            "realized_savings_fraction": None, "prospective_commitment": False}


def start(manifest, endpoint_spec, provenance, output_dir, *, ridge_artifact=None,
          ridge_candidates=None, ridge_normalized_path=None):
    policies.validate_manifest(manifest)
    outcomes.validate_spec(endpoint_spec)
    require(isinstance(provenance, dict) and set(provenance) == PROVENANCE_KEYS, "Invalid provenance fields")
    require(provenance["evidence_class"] in ("archived_development", "synthetic_fixture"),
            "Offline journal does not admit a real prospective campaign")
    require(provenance["data_role"] == outcomes.ROLES[provenance["evidence_class"]]
            and provenance["evidence_class"] == endpoint_spec["evidence_class"]
            and provenance["data_role"] == endpoint_spec["data_role"], "Evidence roles disagree")
    require(_sha(provenance["source_sha256"]) and isinstance(provenance["source_description"], str)
            and provenance["source_description"].strip(), "Source identity required")
    require(endpoint_spec["panel_id"] == manifest["panel_id"]
            and sorted(endpoint_spec["candidate_ids"]) == sorted(c["config_id"] for c in manifest["candidates"])
            and sorted(endpoint_spec["seed_ids"]) == sorted(manifest["seed_ids"])
            and endpoint_spec["terminal_horizon"] == manifest["terminal_horizon"], "Endpoint contract differs from policy cohort")
    ridge_verification = {"status": "abstention_recorded", "actual_candidate_source_verified": False}
    if manifest["ridge"]["status"] == "ranked_structural_support_only":
        require(all(x is not None for x in (ridge_artifact, ridge_candidates, ridge_normalized_path)),
                "Ranked ridge requires authenticated historical artifact and explicit candidate mapping")
        result = selector003.rank_candidates(ridge_artifact, ridge_candidates, ridge_normalized_path)
        require({"status": result["status"], "ranking": result["ranking"], "decision_sha256": result["decision_sha256"]}
                == manifest["ridge"], "Declared ridge order is not the authenticated selector output")
        ridge_verification = {"status": "historical_artifact_and_declared_mapping_verified",
                              "receipt": result, "actual_candidate_source_verified": False}
    else:
        require(all(x is None for x in (ridge_artifact, ridge_candidates, ridge_normalized_path)),
                "Do not attach a ranked model to an abstaining policy")
    contract = {"manifest": manifest, "endpoint_spec": endpoint_spec, "provenance": provenance,
                "ridge_verification": ridge_verification}
    state = policies.initialize(manifest)
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=False)
    return _store(directory, _record(0, "initialize", None, policies.digest(contract), state, contract))


def load(directory, expected_head):
    require(isinstance(expected_head, dict) and set(expected_head) == {"schema", "index", "head_sha256",
            "contract_sha256", "external_timestamp_attested", "prospective_commitment"}, "Expected retained journal receipt required")
    require(expected_head["schema"] == "cog-offline-journal-head-v1" and type(expected_head["index"]) is int
            and expected_head["index"] >= 0 and _sha(expected_head["head_sha256"]), "Invalid journal head")
    require(expected_head["external_timestamp_attested"] is False and expected_head["prospective_commitment"] is False,
            "Offline receipts cannot claim a prospective timestamp")
    paths = sorted(Path(directory).glob("event_*.json"))
    require([p.name for p in paths] == [f"event_{i:04d}.json" for i in range(expected_head["index"] + 1)],
            "Journal inventory differs from independently retained head")
    previous, records, contract_sha = None, [], None
    for index, path in enumerate(paths):
        raw = path.read_bytes()
        record = json.loads(raw)
        require(policies.canonical_bytes(record) == raw, "Journal bytes are not the original canonical serialization")
        require(record["schema"] == "cog-offline-journal-event-v1" and record["index"] == index
                and record["previous_sha256"] == previous, "Broken event chain")
        require(record["component_sha256"] == _code_hashes(), "Journal implementation changed")
        require(record["actual_early_stopping_enabled"] is False and record["budget_credit_fraction"] == 0
                and record["realized_savings_fraction"] is None and record["prospective_commitment"] is False,
                "Offline operating authority changed")
        if index == 0:
            require(record["kind"] == "initialize", "First event must initialize the contract")
            contract_sha = policies.digest(record["payload"])
        require(record["contract_sha256"] == contract_sha, "Frozen contract changed")
        previous = hashlib.sha256(raw).hexdigest()
        records.append(record)
    require(previous == expected_head["head_sha256"] and contract_sha == expected_head["contract_sha256"],
            "Stored history differs from independently retained head")
    return records


def _project(manifest, raw_rows, previous_raw=None):
    """Authenticate complete raw seed inventory before collapsing a prefix."""
    require(isinstance(raw_rows, list), "Raw seed observations must be a list")
    policies.canonical_bytes(raw_rows)
    ids = {c["config_id"] for c in manifest["candidates"]}
    expected = {(cid, seed) for cid in ids for seed in manifest["seed_ids"]}
    previous = {(r["config_id"], r["seed"]): r for r in (previous_raw or [])}
    observed = {}
    for row in raw_rows:
        require(isinstance(row, dict) and set(row) == policies.OBSERVATION_KEYS | {"seed"},
                "Only current raw seed language/resource prefix fields are allowed")
        require(isinstance(row["config_id"], str) and type(row["seed"]) is int, "Invalid raw seed identity")
        key = row["config_id"], row["seed"]
        require(key in expected and key not in observed, "Unknown or duplicate raw seed observation")
        require(outcomes.finite(row["training_seconds"]) and outcomes.finite(row["milestone"])
                and row["milestone"] <= row["training_seconds"] < manifest["terminal_horizon"], "Invalid per-seed training coordinate")
        require(type(row["training_targets"]) is int and row["training_targets"] > 0
                and outcomes.finite(row["language_bpb"]) and row["language_bpb"] >= 0, "Invalid raw exposure or language value")
        if key in previous:
            require(row["training_seconds"] > previous[key]["training_seconds"]
                    and row["training_targets"] > previous[key]["training_targets"], "One seed's resource counters decreased")
        observed[key] = row
    require(set(observed) == expected, "Missing required raw seed observation; no partial seed averages")
    projected = []
    for cid in sorted(ids):
        rows = [observed[cid, seed] for seed in manifest["seed_ids"]]
        require(len({r["milestone"] for r in rows}) == 1, "Seeds at different resource milestones")
        projected.append({"config_id": cid, "milestone": rows[0]["milestone"],
                          "training_seconds": math.fsum(r["training_seconds"] / len(rows) for r in rows),
                          "training_targets": min(r["training_targets"] for r in rows),
                          "language_bpb": math.fsum(r["language_bpb"] / len(rows) for r in rows)})
    return projected


def append_prefix(directory, expected_head, raw_seed_rows):
    records = load(directory, expected_head)
    last, contract = records[-1], records[0]["payload"]
    require(last["kind"] != "adjudicate", "Cannot add observations after endpoint adjudication")
    previous = last["payload"]["raw_seed_rows"] if last["kind"] == "prefix" else None
    projected = _project(contract["manifest"], raw_seed_rows, previous)
    state = policies.advance(contract["manifest"], last["state"], projected)
    payload = {"raw_seed_rows": raw_seed_rows, "projected_rows": projected,
               "projection": "mean language and measured time; minimum target count; all declared seeds required"}
    return _store(directory, _record(last["index"] + 1, "prefix", expected_head["head_sha256"],
                                     last["contract_sha256"], state, payload))


def append_endpoints(directory, expected_head, rows):
    records = load(directory, expected_head)
    last, contract = records[-1], records[0]["payload"]
    require(last["kind"] != "adjudicate" and last["state"]["next_milestone"] is None,
            "All declared prefix decisions must be frozen before endpoint adjudication")
    paths = policies.policy_paths(contract["manifest"], last["state"])
    shortlists = {name: item["finalists"] for name, item in last["state"]["policies"].items()}
    result = outcomes.adjudicate(contract["endpoint_spec"], rows, shortlists)
    previous = {(r["config_id"], r["seed"]): r for r in last["payload"]["raw_seed_rows"]}
    for row in rows:
        if row["status"] == "complete":
            require(row["training_targets"] > previous[row["config_id"], row["seed"]]["training_targets"],
                    "Complete terminal training exposure must advance beyond every seed's last prefix")
    record = _record(last["index"] + 1, "adjudicate", expected_head["head_sha256"], last["contract_sha256"],
                     last["state"], {"endpoints": rows, "adjudication": result, "hypothetical_paths": paths})
    return _store(directory, record), result
