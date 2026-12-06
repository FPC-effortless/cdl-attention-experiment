"""Interactive, source-pinned MoLab campaign; no detached worker or uploads.

Open this file as a marimo notebook. Scientific source remains pinned to
b5bd460557a90f577e7da2d42071e74a27303d14. This is a reproducible launcher,
not a promise that a different notebook will share existing cache entries.
"""
import marimo

app = marimo.App(width="medium")


@app.cell
def _():
    import hashlib
    import io
    import json
    import os
    import platform
    import sys
    from pathlib import Path
    from urllib.request import urlopen
    import zipfile
    import marimo as mo

    # Set before importing/initializing CUDA in this notebook.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import numpy as np
    import torch
    return Path, hashlib, io, json, mo, np, platform, sys, torch, urlopen, zipfile


@app.cell
def _(Path, hashlib, json, sys, urlopen):
    SOURCE_COMMIT = "b5bd460557a90f577e7da2d42071e74a27303d14"
    MANIFEST_SHA256 = "7a1d6d3cd68106262997468f7ba7aa93f79f6731d60aaa8da5adc74b446b5a54"
    DATA_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
    SEEDS = (17, 29, 43)
    STAGES = (64, 256, 1024, 3072)
    source_directory = str(Path("/tmp") / f"cog-walsh002-source-{SOURCE_COMMIT[:12]}")
    data_directory = "/tmp/cog-walsh002-data"
    _manifest_relative = "research/cog-mirage-walsh-002/SOURCE_MANIFEST.json"
    _remote = f"https://raw.githubusercontent.com/FPC-effortless/cdl-attention-experiment/{SOURCE_COMMIT}/"
    _root = Path(source_directory)
    _root.mkdir(parents=True, exist_ok=True)
    _manifest_path = _root / _manifest_relative
    if _manifest_path.exists():
        _raw_manifest = _manifest_path.read_bytes()
    else:
        with urlopen(_remote + _manifest_relative, timeout=60) as _response:
            _raw_manifest = _response.read()
    if hashlib.sha256(_raw_manifest).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Pinned source manifest SHA-256 mismatch")
    source_manifest = json.loads(_raw_manifest)
    if len(source_manifest["files"]) != 16 or source_manifest["dataset_revision"] != DATA_REVISION:
        raise ValueError("Unexpected pinned source inventory")
    for _relative, _record in source_manifest["files"].items():
        _path = Path(_relative)
        if _path.is_absolute() or ".." in _path.parts or not _relative.startswith("research/"):
            raise ValueError("Unsafe source-manifest path")
        _destination = _root / _path
        if _destination.exists():
            _payload = _destination.read_bytes()
        else:
            with urlopen(_remote + _relative, timeout=60) as _response:
                _payload = _response.read()
        if len(_payload) != _record["bytes"] or hashlib.sha256(_payload).hexdigest() != _record["sha256"]:
            raise ValueError(f"Pinned source mismatch: {_relative}")
        if not _destination.exists():
            _destination.parent.mkdir(parents=True, exist_ok=True)
            _destination.write_bytes(_payload)
    _manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if not _manifest_path.exists():
        _manifest_path.write_bytes(_raw_manifest)
    _module_directory = _root / "research/cog-mirage-walsh-002"
    for _name in ("data", "models", "runtime", "train", "campaign"):
        _loaded = sys.modules.get(_name)
        if _loaded is not None and Path(getattr(_loaded, "__file__", "")).resolve() != (_module_directory / f"{_name}.py").resolve():
            raise RuntimeError(f"An unrelated {_name} module is loaded; restart the notebook kernel")
    if str(_module_directory) not in sys.path:
        sys.path.insert(0, str(_module_directory))
    from models import ARMS

    def verify_source_tree():
        for relative, record in source_manifest["files"].items():
            payload = (Path(source_directory) / relative).read_bytes()
            if len(payload) != record["bytes"] or hashlib.sha256(payload).hexdigest() != record["sha256"]:
                raise ValueError(f"Source changed after bootstrap: {relative}")

    source_receipt = {"source_commit": SOURCE_COMMIT, "source_manifest_sha256": MANIFEST_SHA256,
                      "verified_files": len(source_manifest["files"]), "source_directory": source_directory}
    print(json.dumps({"source_verified": source_receipt}, sort_keys=True))
    return ARMS, DATA_REVISION, MANIFEST_SHA256, SEEDS, SOURCE_COMMIT, STAGES, data_directory, source_directory, source_manifest, source_receipt, verify_source_tree


@app.cell
def _(DATA_REVISION, MANIFEST_SHA256, SOURCE_COMMIT, data_directory, json, mo, np, platform, torch):
    if not torch.cuda.is_available():
        raise RuntimeError("This campaign requires CUDA; there is no CPU fallback")
    from data import prepare_data
    _arrays, data_meta = prepare_data(DATA_REVISION, data_directory)
    del _arrays  # Cached fit reopens verified memmaps; avoid hashing a large closure.
    environment = {"torch": str(torch.__version__), "numpy": str(np.__version__),
                   "python": platform.python_version(), "gpu": torch.cuda.get_device_name()}
    # These key names and values match the live stage64 cell exactly.
    execution_identity = json.dumps({"source": SOURCE_COMMIT,
                                    "manifest": MANIFEST_SHA256,
                                    "data": data_meta, **environment}, sort_keys=True)
    mo.md(f"""## COG Walsh 002 — visible GPU stages

Source `{SOURCE_COMMIT}`. GPU: **{environment['gpu']}**.

Every fit keeps the full **3,072 updates × batch 32 × 1,024 bytes =
100,663,296 targets** schedule. Buttons run sequential panels at absolute
steps 64, 256, 1,024 and 3,072. Earlier panels are progress, not completed fits.
Only train/validation are loaded. No background worker or automatic upload runs.

Each cached fit returns its result **and checkpoint ZIP bytes**. Temporary paths
alone are not durable. Provider cache size/TTL limits still apply; export the
checkpoint bundles before treating long-term custody as complete.
""")
    return data_meta, environment, execution_identity


@app.cell
def _(mo):
    # Verbatim function body from the live stage64 cell; do not redefine it in
    # the running live notebook. Defining-cell ancestry still matters to cache.
    # Imported scientific source is explicitly included in execution_identity;
    # marimo does not automatically hash imported modules' source code.
    @mo.persistent_cache
    def cached_fit(arm, seed, target, execution_identity, previous_zip=None):
        from pathlib import Path as _P
        from data import prepare_data as _data
        from train import Config as _Config, run as _run
        from campaign import pack_run as _pack, restore_run as _restore
        import hashlib as _hash
        import json as _j
        _key = _hash.sha256(execution_identity.encode()).hexdigest()[:20]
        _out = _P("/tmp/cog-walsh002-runs") / _key / ("stage-" + str(target)) / (arm + "-" + str(seed))
        if previous_zip is not None and not _out.exists():
            _restore(previous_zip, _out)
        _arrays, _meta = _data("b08601e04326c79dfdd32d625aee71d232d685c3", _P("/tmp/cog-walsh002-data"))
        _result = _run(_Config(arm=arm, seed=seed, total_steps=3072, batch=32, seq=1024, device="cuda"), _arrays, _meta, _out, stop_after=target)
        return _result, _pack(_out)

    return (cached_fit,)


@app.cell
def _(ARMS, execution_identity, json, mo, verify_source_tree):
    @mo.persistent_cache
    def cached_qualification(identity):
        # The identity explicitly binds imported source, data and environment.
        from gpu_qualification import qualify
        return {"execution_identity": identity, "qualification": qualify()}

    verify_source_tree()
    qualification_receipt = cached_qualification(execution_identity)
    qualification = qualification_receipt["qualification"]
    if qualification_receipt["execution_identity"] != execution_identity:
        raise ValueError("GPU qualification identity mismatch")
    if not qualification.get("all_passed") or {row["arm"] for row in qualification["rows"]} != set(ARMS):
        raise ValueError("All twelve arms must pass actual GPU engineering admission")
    verify_source_tree()
    print("QUALIFICATION_JSON", json.dumps(qualification_receipt, sort_keys=True), flush=True)
    return cached_qualification, qualification, qualification_receipt


@app.cell
def _(ARMS, SEEDS, STAGES, hashlib, io, json, zipfile):
    def validate_cached_pair(result, bundle, arm, seed, target):
        """Runs outside the cache body, so restored cached bytes are checked too."""
        if not isinstance(bundle, bytes) or not bundle:
            raise ValueError("Cache must return checkpoint ZIP bytes, not a local path")
        if (result.get("arm"), result.get("seed"), result.get("step")) != (arm, seed, target):
            raise ValueError("Cached result identity does not match the requested fit/stage")
        if result.get("targets") != target * 32 * 1024 or result.get("full_horizon_targets") != 100663296:
            raise ValueError("Cached result does not use the fixed full-budget schedule")
        if result.get("test_accessed") is not False or result.get("evidence_kind") != "real_text":
            raise ValueError("Cached result is not the real-text development campaign")
        required = {"run.json", "sampler_starts.npy", "metrics.jsonl", "latest.pt", "best.pt", "progress.json", "final.json"}
        with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
            entries = archive.infolist()
            names = [entry.filename for entry in entries]
            if set(names) != required or len(names) != len(required):
                raise ValueError("Unexpected/incomplete checkpoint archive")
            if sum(entry.file_size for entry in entries) > 256 * 1024 * 1024:
                raise ValueError("Checkpoint archive exceeds the small-model protocol")
            if archive.testzip() is not None:
                raise ValueError("Checkpoint archive CRC failed")
            final = json.loads(archive.read("final.json"))
            run_record = json.loads(archive.read("run.json"))
            if final != result or run_record["identity_sha256"] != result["identity_sha256"]:
                raise ValueError("Checkpoint archive and returned result differ")
            cfg = run_record["identity"]["config"]
            expected = {"arm": arm, "seed": seed, "total_steps": 3072, "batch": 32,
                        "seq": 1024, "eval_every": 256, "device": "cuda", "precision": "fp32"}
            if any(cfg.get(key) != value for key, value in expected.items()):
                raise ValueError("Checkpoint config differs from the fixed campaign")
            if hashlib.sha256(archive.read("latest.pt")).hexdigest() != result["latest_checkpoint_sha256"]:
                raise ValueError("Latest checkpoint digest mismatch")
            if hashlib.sha256(archive.read("best.pt")).hexdigest() != result["best_checkpoint_sha256"]:
                raise ValueError("Best checkpoint digest mismatch")
        return {"bundle_sha256": hashlib.sha256(bundle).hexdigest(), "bundle_bytes": len(bundle)}

    def stage_receipt(panel, target, execution_identity):
        if target not in STAGES or set(panel) != {(arm, seed) for seed in SEEDS for arm in ARMS}:
            raise ValueError("Cannot issue a complete stage receipt for an incomplete panel")
        records = []
        for seed in SEEDS:
            paired_hashes = set()
            for arm in ARMS:
                result, bundle = panel[(arm, seed)]
                custody = validate_cached_pair(result, bundle, arm, seed, target)
                paired_hashes.add((result["sample_sha256"], result["sample_plan_sha256"]))
                records.append({"arm": arm, "seed": seed, **custody, "result": result})
            if len(paired_hashes) != 1:
                raise ValueError("Architecture-paired sample exposure differs")
        return {"schema": "cog-walsh002-molab-stage-v1", "target_step": target,
                "status": "complete_full_budget" if target == 3072 else "matched_progress_prefix",
                "completed_stage_fits": len(records), "expected_stage_fits": 36,
                "full_budget_fits": len(records) if target == 3072 else 0,
                "targets_per_fit": target * 32 * 1024,
                "execution_identity": json.loads(execution_identity),
                "execution_identity_sha256": hashlib.sha256(execution_identity.encode("utf-8")).hexdigest(),
                "custody": "Self-produced ZIP bytes returned through mo.persistent_cache; external durable export not established by this receipt",
                "fits": records}

    return stage_receipt, validate_cached_pair


@app.cell
def _(ARMS, SEEDS, STAGES, cached_fit, execution_identity, json, qualification, validate_cached_pair, verify_source_tree):
    def run_panel(target, previous=None):
        verify_source_tree()
        if not qualification.get("all_passed"):
            raise ValueError("Actual GPU qualification has not passed")
        if target not in STAGES:
            raise ValueError("Stage must be 64, 256, 1024 or 3072")
        predecessor = dict(zip(STAGES[1:], STAGES[:-1])).get(target)
        if (previous is None) != (predecessor is None):
            raise ValueError("Stage requires its exact preceding cached panel")
        panel = {}
        for seed in SEEDS:
            for arm in ARMS:
                previous_zip = None
                if previous is not None:
                    old_result, previous_zip = previous[(arm, seed)]
                    validate_cached_pair(old_result, previous_zip, arm, seed, predecessor)
                print(json.dumps({"event": "FIT_START", "arm": arm, "seed": seed, "target": target}), flush=True)
                result, bundle = cached_fit(arm, seed, target, execution_identity, previous_zip)
                custody = validate_cached_pair(result, bundle, arm, seed, target)
                panel[(arm, seed)] = (result, bundle)
                print(json.dumps({"event": "FIT_DONE", **result, **custody}), flush=True)
        verify_source_tree()
        return panel
    return (run_panel,)


@app.cell
def _(mo):
    run64 = mo.ui.run_button(label="Run / restore all 36 fits to step 64")
    run256 = mo.ui.run_button(label="Continue / restore all 36 fits to step 256")
    run1024 = mo.ui.run_button(label="Continue / restore all 36 fits to step 1024")
    run3072 = mo.ui.run_button(label="Complete / restore all 36 fits to step 3072")
    mo.vstack([run64, run256, run1024, run3072])
    return run64, run256, run1024, run3072


@app.cell
def _(execution_identity, json, mo, run64, run_panel, stage_receipt):
    mo.stop(not run64.value, "Run the first visible stage to produce or restore cached checkpoints.")
    stage64 = run_panel(64)
    receipt64 = stage_receipt(stage64, 64, execution_identity)
    print(json.dumps(receipt64, sort_keys=True), flush=True)
    mo.download(json.dumps(receipt64, indent=2).encode("utf-8"), filename="cog-walsh002-stage64-receipt.json", mimetype="application/json")
    return receipt64, stage64


@app.cell
def _(mo):
    replay64_button = mo.ui.run_button(label="Replay 36 step-64 checkpoints and profile 12 seed-17 models")
    replay64_button
    return (replay64_button,)


@app.cell
def _(ARMS, DATA_REVISION, MANIFEST_SHA256, SOURCE_COMMIT, data_directory, data_meta,
      execution_identity, hashlib, io, json, mo, qualification, receipt64,
      replay64_button, stage64, torch, validate_cached_pair, verify_source_tree, zipfile):
    mo.stop(not replay64_button.value, "Optional inference-only replay; stage64 training is not rerun by this button.")
    import base64 as _base64
    import math as _math
    from models import build_model as _build_model
    from train import evaluate as _evaluate
    from runtime import benchmark_model as _benchmark_model
    from data import prepare_data as _prepare_data
    from analyze import summarize as _summarize

    verify_source_tree()
    if len(stage64) != 36 or set(stage64) != {(a, s) for a in ARMS for s in (17, 29, 43)}:
        raise ValueError("Replay requires the complete original 36-fit step-64 panel")
    _arrays64, _metadata64 = _prepare_data(DATA_REVISION, data_directory)
    if _metadata64 != data_meta:
        raise ValueError("Replay dataset manifest changed")
    _expected_bundles = {(row["arm"], row["seed"]): row for row in receipt64["fits"]}
    _device64 = torch.device("cuda")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    replay64 = []
    profiles64 = []
    for (_arm64, _seed64), (_record64, _bundle64) in stage64.items():
        _custody64 = validate_cached_pair(_record64, _bundle64, _arm64, _seed64, 64)
        _expected64 = _expected_bundles[(_arm64, _seed64)]
        if any(_custody64[key] != _expected64[key] for key in ("bundle_sha256", "bundle_bytes")):
            raise ValueError("Cached ZIP differs from the completed step-64 receipt")
        with zipfile.ZipFile(io.BytesIO(_bundle64)) as _zip64:
            if _zip64.testzip() is not None:
                raise ValueError("Checkpoint ZIP CRC failed during inference replay")
            _checkpoint_bytes64 = _zip64.read("latest.pt")
        if hashlib.sha256(_checkpoint_bytes64).hexdigest() != _record64["latest_checkpoint_sha256"]:
            raise ValueError("Replay checkpoint SHA-256 mismatch")
        _checkpoint64 = torch.load(io.BytesIO(_checkpoint_bytes64), map_location="cpu", weights_only=True)
        if _checkpoint64["step"] != 64 or _checkpoint64["identity_sha256"] != _record64["identity_sha256"]:
            raise ValueError("Replay checkpoint stage or training identity changed")
        _model64 = _build_model(_arm64, seed=_seed64).to(_device64)
        _model64.load_state_dict(_checkpoint64["model"], strict=True)
        _score64 = _evaluate(_model64, _arrays64["validation"], 1024, 32, _device64)
        _expected_targets64 = len(_arrays64["validation"]) - 1
        if _score64["targets"] != _expected_targets64 or _score64["targets"] != _record64["final_validation"]["targets"]:
            raise ValueError("Full validation target coverage differs from the trained receipt")
        _difference64 = abs(_score64["bpb"] - _record64["validation_bpb"])
        if not _math.isfinite(_difference64) or _difference64 > 1e-10:
            raise ValueError(f"Validation replay differs by {_difference64} BPB for {_arm64}/{_seed64}")
        _replay64 = {"arm": _arm64, "seed": _seed64, "step": _checkpoint64["step"],
                     "checkpoint_sha256": _record64["latest_checkpoint_sha256"], "validation": _score64,
                     "recorded_bpb": _record64["validation_bpb"], "absolute_bpb_difference": _difference64,
                     "allowed_absolute_bpb_difference": 1e-10, **_custody64}
        replay64.append(_replay64)
        print("REPLAY_ROW", json.dumps(_replay64), flush=True)
        if _seed64 == 17:
            _profile64 = _benchmark_model(_model64, _arrays64["validation"], "cuda",
                                          contexts=(128, 512, 1024), repeats=3, decode_tokens=16)
            profiles64.append({"arm": _arm64, "seed": _seed64, "step": 64,
                               "checkpoint_sha256": _record64["latest_checkpoint_sha256"], "runtime": _profile64})
            print("PROFILE_DONE", _arm64, flush=True)
        del _model64, _checkpoint64, _checkpoint_bytes64
    if len(replay64) != 36 or len(profiles64) != 12 or {row["arm"] for row in profiles64} != set(ARMS):
        raise ValueError("Incomplete checkpoint replay or serving profile")
    verify_source_tree()
    gpu_evidence64 = {
        "schema": "cog-walsh002-observed-gpu-v1", "source_commit": SOURCE_COMMIT,
        "source_manifest_sha256": MANIFEST_SHA256,
        "notebook_url": "https://molab.marimo.io/notebooks/nb_Sp7mBGJvo5tVWuWsoMVwmN",
        "data": data_meta, "qualification": qualification, "execution_key": execution_identity,
        "results": [value[0] for value in stage64.values()],
        "summary": _summarize([value[0] for value in stage64.values()]),
        "replay": replay64, "serving_profiles": profiles64, "replay_optimizer_updates": 0,
        "limitations": "Step 64 is a warmup prefix of 3072, not a full-budget result; checkpoints returned through provider cache, external archival unverified; same-environment inference replay, not external replication; serving profiles use only seed17 checkpoints and 3 repeats, with teacher-forced cached decode; download success is not established by displaying a link.",
    }
    gpu_evidence64_bytes = json.dumps(gpu_evidence64, indent=2).encode("utf-8")
    print("REPLAY_SUMMARY", json.dumps({"fits": len(replay64), "profiles": len(profiles64),
          "all_exact": all(row["absolute_bpb_difference"] == 0 for row in replay64),
          "max_bpb_error": max(row["absolute_bpb_difference"] for row in replay64),
          "evidence_bytes": len(gpu_evidence64_bytes),
          "evidence_sha256": hashlib.sha256(gpu_evidence64_bytes).hexdigest()}), flush=True)
    # A supported HTML data link is an optional export attempt; browsers can
    # block it. The text receipt is also rendered for copying if needed.
    print("GPU_EVIDENCE_JSON", json.dumps(gpu_evidence64, sort_keys=True), flush=True)
    mo.Html('<a download="gpu_stage64_evidence.json" href="data:application/json;base64,'
            + _base64.b64encode(gpu_evidence64_bytes).decode("ascii")
            + '">Download complete step-64 GPU JSON evidence</a>')
    return gpu_evidence64, gpu_evidence64_bytes, profiles64, replay64


@app.cell
def _(execution_identity, json, mo, run256, run_panel, stage64, stage_receipt):
    mo.stop(not run256.value, "Stage 64 is retained; continue when ready.")
    stage256 = run_panel(256, stage64)
    receipt256 = stage_receipt(stage256, 256, execution_identity)
    print(json.dumps(receipt256, sort_keys=True), flush=True)
    mo.download(json.dumps(receipt256, indent=2).encode("utf-8"), filename="cog-walsh002-stage256-receipt.json", mimetype="application/json")
    return receipt256, stage256


@app.cell
def _(execution_identity, json, mo, run1024, run_panel, stage256, stage_receipt):
    mo.stop(not run1024.value, "Stage 256 is retained; continue when ready.")
    stage1024 = run_panel(1024, stage256)
    receipt1024 = stage_receipt(stage1024, 1024, execution_identity)
    print(json.dumps(receipt1024, sort_keys=True), flush=True)
    mo.download(json.dumps(receipt1024, indent=2).encode("utf-8"), filename="cog-walsh002-stage1024-receipt.json", mimetype="application/json")
    return receipt1024, stage1024


@app.cell
def _(execution_identity, json, mo, run3072, run_panel, stage1024, stage_receipt):
    mo.stop(not run3072.value, "Stage 1024 is retained; continue when ready.")
    stage3072 = run_panel(3072, stage1024)
    receipt3072 = stage_receipt(stage3072, 3072, execution_identity)
    print(json.dumps(receipt3072, sort_keys=True), flush=True)
    mo.download(json.dumps(receipt3072, indent=2).encode("utf-8"), filename="cog-walsh002-stage3072-receipt.json", mimetype="application/json")
    return receipt3072, stage3072


@app.cell
def _(mo):
    mo.md("""### Checkpoint custody and resuming

`stage64[(arm, seed)][1]` (and later stage dictionaries) is the actual checkpoint
ZIP byte string. Small JSON receipts above contain its SHA-256 and size. Printing
or copying a receipt preserves identifiers, not checkpoint bytes. A download
widget being displayed does not prove its download succeeded.

On a new session, rerun the pinned bootstrap and stage buttons in order. Cached
function returns can restore previous ZIP bytes even if `/tmp` was discarded;
the next stage restores those bytes into a different stage directory. If cache
entries have expired, an independently retained checkpoint ZIP is required to
recover that work. No cache eviction bypass, keepalive or external upload is used.

This file does not change the existing live notebook's cached function during a
run. Its code/closure identity may differ from the original notebook, so importing
it into another notebook is not a guarantee of hitting the original cache.

Official references: [marimo caching](https://docs.marimo.io/api/caching/),
[MoLab storage](https://marimo.io/blog/seamless-storage-in-molab).
""")
    return


if __name__ == "__main__":
    app.run()
