# COG Walsh 002 — controlled compression and combined memory

This implements the five requested controls and seven additive-memory ablations, with three paired seeds each. **The combined architecture exists; preserved intelligence and full-budget superiority are not established.** Read [PROTOCOL.md](PROTOCOL.md) before interpreting results and [SYNTHESIS.md](SYNTHESIS.md) for the historical evidence behind each ingredient.

## Interpretation correction: exposure and compute answer different questions

The completed 001 screen measures validation quality at equal training exposure. It does not establish which model reaches the best quality within a common hardware-time budget. A faster model can consume more examples and optimizer updates in that budget and may catch up or surpass a model that initially learns more per example. Existing CPU timings came from different hosted jobs; the short 002 GPU timings are measurements of the current implementation, not equal-time learning curves. Neither justifies a general architecture decision.

The separate [equal-compute pilot protocol](EQUAL_COMPUTE_PROTOCOL.md) fixes five primary arms, three paired seeds, 60 seconds of synchronized training wall time per fit, and observations at 15/30/60 seconds. Learning-rate progress follows the same time horizon for every arm. Faster models receive the additional steps their measured throughput permits. Hardware training time, target exposure, validation/setup/export time and FLOPs are kept distinct. This supplements the exposure-matched experiment without altering its frozen source or rewriting its observations.

**The equal-time pilot is complete: 15/15 fresh fits and 45/45 exact saved-model validation replays.** At the 60-second boundary, mean validation BPB is native 3.04203, Walsh 3.43849, Band 3.40070, dense-small 3.45882 and A0 2.05191. A0 processes about 10.7× native target presentations per training second; Walsh throughput is approximately native. All 15 downloaded bundles and 14,858 timed updates passed the separate CPU consistency audit. These are budget- and implementation-specific development results. See [EQUAL_COMPUTE_RESULTS.md](EQUAL_COMPUTE_RESULTS.md) for the trajectories, uncertainty, timing scope and checkpoint provenance.

The five primary models are unmodified Native HH, COG-Walsh, COG-Band, similarly sized dense GEGLU, and historical attention A0. The combined candidate uses the unchanged HH recurrent and associative memories, Walsh-banded FFNs, physically pruned slow state and a source-separated cross-layer bus. Cross-versus-geometry pairs isolate the routing metadata. `models.py` contains every model; inherited sources remain unchanged.

## What has actually been checked

- Original operators: 442 independent numerical/gradient/causality/continuation and initialization checks; raw records in `evidence/audit_original_results.json`.
- All 12 variants: finite forward/backward, paired initial weights, causality, arbitrary-chunk/token continuation, active slow-state restoration, bus reset, original wrapper and slow-subgraph parity. See `evidence/combined_models_checks.json`.
- Runtime: logical versus retained storage, compact-clone ownership and 36 raw/compact continuation comparisons; `evidence/runtime_cpu.json` records an untrained single-thread CPU engineering profile, not trained quality.
- Resumable training: exact optimizer/model/RNG recovery fixtures and development-data isolation. See `test_training.py` and its evidence receipt.
- Semantic scoring: exact bytes, strict whole-family success, declared stopping rule and halfway serialization. Eight adapter tests passed; no semantic benchmark result is implied.

The recovered original 001 CPU training screen is recorded separately in [ORIGINAL_001_RESULTS.md](ORIGINAL_001_RESULTS.md) and `evidence/original_001_screen.json`. It uses a different schedule and an initialization confound in dense_small. Those records are preserved, never pooled with 002. The original run is [47670802941](https://github.com/FPC-effortless/cdl-attention-experiment/actions/runs/47670802941).

The first complete native/Walsh/Band three-seed screen does not establish preservation: mean validation BPB is 2.656587, 3.028516 and 3.031483 respectively at 2,097,152 targets per fit. Walsh is about 14% worse than native and is not consistently better than Band across seeds. This is a budget-specific development result, not a conclusion about converged models or semantic intelligence.

## Reproduce engineering checks

Use a supported PyTorch and NumPy installation. The local check environment and exact versions are recorded in evidence. Tests use only declared engineering fixtures.

```bash
python research/cog-mirage-walsh-002/audit_original.py
python -m unittest discover -s research/cog-mirage-walsh-002 -p 'test_*.py' -v
python research/cog-mirage-walsh-002/test_runtime.py --profile-cpu --threads 1 --repeats 3
```

## Train on the pinned real corpus

Requires CUDA, PyTorch, NumPy, huggingface_hub and pyarrow. The loader downloads official train/validation parquet shards at a full commit, verifies encoded byte hashes, and does not retrieve TEST. No alternative corpus is silently substituted.

```bash
python research/cog-mirage-walsh-002/campaign.py \
  --cache-dir ./cog-walsh002-data \
  --root ./cog-walsh002-runs \
  --stop-after 3072
```

This is **36 fits × 100,663,296 byte targets**, not a tiny proxy for the full experiment. `--stop-after 64` executes a matched progress prefix while keeping the full 3,072-update optimizer schedule. Rerun the same directory with a later absolute stopping point to resume. Configuration, numerical-environment, source or corpus mismatches are rejected. Do not mix receipts from different horizon prefixes.

The live interactive GPU notebook is [COG Walsh 002](https://molab.marimo.io/notebooks/nb_Sp7mBGJvo5tVWuWsoMVwmN). The reusable [molab.py](molab.py) launcher and [MOLAB.md](MOLAB.md) preserve the scientific source at commit `b5bd460557a90f577e7da2d42071e74a27303d14`, validate all sixteen source files, and expose visible absolute-step panels. A later CI-only commit installs the missing pinned `huggingface_hub` test dependency without changing that scientific source. Both ordinary CI and the then-current 27 numerical/recovery tests passed on `392761569f2fde295ee97450d698399a0465e008`. The expanded local suite now passes 35 tests, including eight strict evidence-verifier tests.

All twelve architectures passed the actual CUDA integrity checks on an NVIDIA RTX PRO 6000 Blackwell Server Edition with PyTorch 2.11.0+cu130. **All 36 arm/seed runs then completed 64 training steps on the pinned WikiText bytes**, totaling 75,497,472 target-byte presentations. Each actual latest checkpoint was loaded into a fresh model and reproduced full validation BPB exactly. All 36 downloaded checkpoint bundles also passed the strict CPU evidence verifier and were saved together in a 430,673,107-byte export. See [GPU_RESULTS.md](GPU_RESULTS.md) for the complete observed results, serving measurements, hashes and limitations.

These are paused prefixes covering 2.0833% of the declared schedule. **No 3,072-step fit has completed, and no trained semantic benchmark has run.** The early scores are not directly comparable with the completed original 001 screen, which uses 16 times as many optimizer updates and a different schedule. The new GPU measurements show no training-loop or prefill speed benefit from plain Walsh, while the combined geometric model's prefill is 8.29 times native in this eager implementation. The combined model must demonstrate a benefit before that cost can be justified.

## Interpret the outcome

`analyze.py` verifies paired exposure/sample hashes and reports every required seed, missing fits, paired relative BPB differences and uncertainty. It cannot mark an incomplete prefix as passing the full-budget noninferiority criterion. A 1% BPB margin is a language-loss decision rule, not a definition of intelligence. `semantic_eval.py` requires a separately frozen development fixture with provenance, task-appropriate answer format and strict family scoring.

Both weight storage and the remaining state must be reported. Walsh/Band have 277,926 stored parameters; the combined variants have 294,040 versus Native HH's 1,077,504. Compression leaves native state dimensions unchanged; slow state and the bus add state. The CPU engineering screen already reveals that the bus can substantially slow prefill. It must earn that cost through an actual measured benefit.

No production merge, deployment, external outreach or new paid-compute purchase is part of this change.

### Verify receipts before making language-quality claims

Use the separate `verify_results.py` gate on a directory of run folders, a directory of trusted self-produced checkpoint ZIPs, or individual ZIPs. It checks the frozen source and corpus hashes, the full 3,072 × 32 × 1,024 schedule, exact arm/seed membership, numerical environment, actual saved sample plans, checkpoint bytes and receipt identities before calling `analyze.py`:

```bash
python research/cog-mirage-walsh-002/verify_results.py ./cog-walsh002-runs --out verified-panel.json
```

Complete 36-fit prefixes such as step 64 remain descriptive and cannot pass full-horizon gates. The 1% noninferiority rule applies only to Walsh versus Native HH; Walsh-versus-Band and geometry benefits require a nominal paired interval entirely below zero after the full panel finishes. This verifier does not independently replay inference or establish semantic competence. It is an additional evidence-review utility: the frozen scientific implementation and `SOURCE_MANIFEST.json` are unchanged.
