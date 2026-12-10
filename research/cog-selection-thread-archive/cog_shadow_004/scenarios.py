"""Explicitly synthetic prospective outcomes; real historical ridge prior only."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import policies
from vendor import selector003


SOURCE = Path(__file__).parent / "historical_inputs/SEARCH002_normalized.json"


def scenario_contract():
    artifact = selector003.build_artifact(SOURCE)
    names = {"NN_native_native", "NN_presence_native", "NN_native_factor", "SS_native_native", "BB_native_native"}
    descriptors = [{"config_id": "SYNTHETIC_REPEAT__" + cell["historical_config_id"],
                    "family": cell["family"], "temporal_pattern": cell["temporal_pattern"],
                    "bank_mode": cell["bank_mode"], "address_mode": cell["address_mode"],
                    "parameter_count": cell["features"]["parameter_count"]}
                   for cell in artifact["structural_support"] if cell["historical_config_id"] in names]
    receipt = selector003.rank_candidates(artifact, descriptors, SOURCE)
    manifest = policies.synthetic_manifest()
    manifest.update(campaign_id="SYNTHETIC-FUTURE-COHORT-NOT-A-MODEL-RUN", panel_id="SYNTHETIC-PAIRED-SEEDS",
                    observation_mode="paired_seed_mean", seed_ids=[11, 23, 41],
                    candidates=[{"config_id": d["config_id"], "stratum": d["temporal_pattern"]} for d in descriptors],
                    diversity_quotas={"BB": 1},
                    ridge={k: receipt[k] for k in ("status", "ranking", "decision_sha256")})
    ids = [c["config_id"] for c in manifest["candidates"]]
    spec = {"schema": "cog-shadow-panel-endpoints-v1", "panel_id": manifest["panel_id"],
            "candidate_ids": ids, "seed_ids": manifest["seed_ids"], "terminal_horizon": 100,
            "data_role": "synthetic_development", "evidence_class": "synthetic_fixture",
            "adequacy_status": "synthetic_adequate", "language_gate_bpb": 3.0,
            "memory_gates": {"paired_retrieval_short": 0.9, "paired_retrieval_long": 0.9,
                             "revision": 0.9, "preservation": 0.9},
            "minimum_training_targets": 1000, "minimum_memory_examples": 100}
    provenance = {"evidence_class": "synthetic_fixture", "data_role": "synthetic_development",
                  "source_sha256": policies.digest("SYNTHETIC shared-prefix worlds; no model outcomes"),
                  "source_description": "Fictional prefixes and endpoints; authenticated historical ridge is only a prior"}
    binding = {"ridge_artifact": artifact, "ridge_candidates": descriptors, "ridge_normalized_path": SOURCE}
    return manifest, spec, provenance, binding


def scenario_prefix(manifest, index):
    milestone = manifest["prefix_milestones"][index]
    nn = sorted(c["config_id"] for c in manifest["candidates"] if c["stratum"] == "NN")
    rows = []
    for candidate in manifest["candidates"]:
        cid, stratum = candidate["config_id"], candidate["stratum"]
        loss = 4.0 - 0.2 * index if stratum == "BB" else 2.8 - 0.1 * index if stratum == "SS" else 2.0 + 0.05 * nn.index(cid) - 0.1 * index
        for seed in manifest["seed_ids"]:
            rows.append({"config_id": cid, "seed": seed, "milestone": milestone,
                         "training_seconds": milestone + 0.01, "training_targets": milestone * 100,
                         "language_bpb": loss})
    return rows


def scenario_endpoints(manifest, spec, world):
    if world not in ("late_memory_capable", "no_joint_qualifier", "only_fast_capable"):
        raise ValueError("Unknown synthetic endpoint world")
    fast = min(c["config_id"] for c in manifest["candidates"] if c["stratum"] == "NN")
    rows = []
    for candidate in manifest["candidates"]:
        cid = candidate["config_id"]
        competent = (world == "late_memory_capable" and candidate["stratum"] == "BB") or (world == "only_fast_capable" and cid == fast)
        for seed in manifest["seed_ids"]:
            rows.append({"config_id": cid, "seed": seed, "status": "complete", "resource_horizon": 100,
                         "role": "synthetic_development", "protected": False,
                         "training_targets": 10_000, "memory_examples": 100,
                         "language_bpb": 2.7 if candidate["stratum"] == "BB" else 2.2 if candidate["stratum"] == "SS" else 1.7,
                         "memory": {metric: 0.95 if competent else 0.0 for metric in spec["memory_gates"]}})
    return rows


def scenario_ledger(manifest):
    """Fictional work counters; BB uses two devices to expose quota tradeoffs."""
    rungs = manifest["prefix_milestones"] + [manifest["terminal_horizon"]]
    candidates = [{"config_id": c["config_id"], "required_seeds": manifest["seed_ids"],
                   "hardware": "SYNTHETIC_DEVICE", "device_count": 2 if c["stratum"] == "BB" else 1,
                   "target_unit": "utf8_byte_targets"} for c in manifest["candidates"]]
    trials = []
    for candidate in candidates:
        for seed in manifest["seed_ids"]:
            observations = [{"rung": r, "training_seconds": r + 0.01, "training_targets": r * 100,
                             "evaluation_seconds": (i + 1) * 0.5, "evaluation_targets": (i + 1) * 10,
                             "checkpoint_seconds": (i + 1) * 0.1} for i, r in enumerate(rungs)]
            phases = {"setup_seconds": 2.0, "warmup_seconds": 1.0, "evaluation_seconds": 2.5,
                      "checkpoint_seconds": 0.5, "logging_seconds": 0.2}
            trials.append({"config_id": candidate["config_id"], "seed": seed, "status": "complete",
                           "observations": observations, "local_fit_seconds": 106.21,
                           "full_phase_seconds": phases, "warmup_targets": 20})
    return {"schema": "cog-shadow-trajectories-v1", "campaign_id": manifest["campaign_id"],
            "evidence_class": "synthetic_fixture", "source_sha256": policies.digest("SYNTHETIC costs"),
            "rung_unit": "nominal_training_seconds", "rungs": rungs, "candidates": candidates,
            "trials": trials, "shared_events": [],
            "scope": "SYNTHETIC arithmetic only: two-device BB assumption, no measured architecture cost"}
