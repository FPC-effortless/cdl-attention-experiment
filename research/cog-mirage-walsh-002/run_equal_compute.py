"""Reproduce the frozen fifteen-fit equal-training-time pilot on CUDA.

This is an optional command-line caller of the same audited runner used in
MoLab. It changes no model, optimizer, sampling, timing or schedule policy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from analyze_equal_compute import summarize
from data import prepare_data
from equal_compute import DATA_REVISION, EqualComputeConfig, ORDER, run, source_identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    args = parser.parse_args()
    # Inspect the protocol and create a dedicated output directory before use.
    # The scientific runner rejects incompatible existing files and no GPU is
    # substituted with CPU. No paid allocation is provisioned by this script.
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for the scientific pilot; no CPU fallback")
    sources = source_identity()
    arrays, metadata = prepare_data(DATA_REVISION, args.cache_dir)
    args.root.mkdir(parents=True, exist_ok=True)
    results, failures = [], []
    for arm, seed in ORDER:
        try:
            result = run(EqualComputeConfig(arm=arm, seed=seed), arrays, metadata,
                         args.root / f"{arm}-{seed}")
            results.append(result)
        except Exception as error:
            failures.append({"arm": arm, "seed": seed,
                             "error_type": type(error).__name__, "message": str(error)})
        ledger = {"schema": "cog-equal-time-cli-ledger-v1", "sources": sources,
                  "caller_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "actual_attempt_order": [list(pair) for pair in ORDER[:len(results) + len(failures)]],
                  "expected_fits": len(ORDER), "completed_fits": len(results),
                  "results": results, "failures": failures}
        (args.root / "panel.json").write_text(json.dumps(ledger, indent=2, allow_nan=False))
    if failures or len(results) != len(ORDER):
        raise SystemExit("Incomplete pilot: all failures are preserved in panel.json")
    plans = {(arm, seed): args.root / f"{arm}-{seed}" / "consumed_starts.npy"
             for arm, seed in ORDER}
    analysis = summarize(results, sample_plans=plans)
    (args.root / "analysis.json").write_text(json.dumps(analysis, indent=2, allow_nan=False))
    print(json.dumps({"completed_fits": len(results), "training_budget_seconds_per_fit": 60,
                      "analysis": str(args.root / "analysis.json")}, sort_keys=True))


if __name__ == "__main__":
    main()
