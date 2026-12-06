"""Visible, resumable stages for the preregistered 36-fit campaign."""
from __future__ import annotations

import argparse
import dataclasses
import io
import json
from pathlib import Path
import zipfile

from models import ARMS
from train import Config, run
from data import prepare_data

SEEDS = (17, 29, 43)
REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"


def pack_run(directory):
    """Export only this run's recovery files, without credentials or datasets."""
    directory = Path(directory)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for name in ("run.json", "sampler_starts.npy", "metrics.jsonl", "latest.pt", "best.pt", "progress.json", "final.json"):
            path = directory / name
            if path.exists():
                archive.write(path, name)
    return buffer.getvalue()


def restore_run(bundle, directory):
    """Restore a trusted self-produced bundle after path/size validation."""
    directory = Path(directory)
    allowed = {"run.json", "sampler_starts.npy", "metrics.jsonl", "latest.pt", "best.pt", "progress.json", "final.json"}
    with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
        entries = archive.infolist()
        names = [entry.filename for entry in entries]
        if len(set(names)) != len(names) or not set(names) <= allowed:
            raise ValueError("Unexpected or duplicate checkpoint archive paths")
        if not {"run.json", "latest.pt", "metrics.jsonl"} <= set(names):
            raise ValueError("Incomplete recovery bundle")
        if sum(entry.file_size for entry in entries) > 256 * 1024 * 1024:
            raise ValueError("Recovery bundle exceeds this small-model protocol")
        directory.mkdir(parents=True, exist_ok=True)
        for name in names:
            target = directory / name
            payload = archive.read(name)
            if target.exists() and target.read_bytes() != payload:
                raise ValueError(f"Refusing to overwrite different existing evidence: {target}")
            target.write_bytes(payload)


def run_stage(root, arrays, metadata, stop_after, arms=ARMS, seeds=SEEDS, config_overrides=None):
    """Train every declared arm/seed to the same absolute horizon prefix.

    Failed fits are preserved and do not remove other arms from the requested
    panel. Caller sees failures in the returned ledger and must not aggregate
    them as successes. There is no detached process or automatic retry.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    results, failures = [], []
    for seed in seeds:
        for arm in arms:
            config = Config(arm=arm, seed=seed, **(config_overrides or {}))
            try:
                result = run(config, arrays, metadata, root / f"{arm}-{seed}", stop_after=stop_after)
                results.append(result)
            except Exception as error:
                failures.append({"arm": arm, "seed": seed, "error_type": type(error).__name__, "error": str(error)})
            ledger = {"stop_after": stop_after, "expected_fits": len(arms) * len(seeds),
                      "results": results, "failures": failures, "all_requested_succeeded": not failures and len(results) == len(arms) * len(seeds)}
            (root / f"stage-{stop_after}.json").write_text(json.dumps(ledger, indent=2))
    return ledger


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--stop-after", type=int, default=3072)
    args = parser.parse_args()
    arrays, metadata = prepare_data(REVISION, args.cache_dir)
    ledger = run_stage(args.root, arrays, metadata, args.stop_after)
    if not ledger["all_requested_succeeded"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
