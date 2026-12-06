# COG Walsh 002 — controlled compression and combined memory

This implements the five requested controls and seven additive-memory ablations, with three paired seeds each. **The combined architecture exists; preserved intelligence and full-budget superiority are not established.** Read [PROTOCOL.md](PROTOCOL.md) before interpreting results and [SYNTHESIS.md](SYNTHESIS.md) for the historical evidence behind each ingredient.

The five primary models are unmodified Native HH, COG-Walsh, COG-Band, similarly sized dense GEGLU, and historical attention A0. The combined candidate uses the unchanged HH recurrent and associative memories, Walsh-banded FFNs, physically pruned slow state and a source-separated cross-layer bus. Cross-versus-geometry pairs isolate the routing metadata. `models.py` contains every model; inherited sources remain unchanged.

## What has actually been checked

- Original operators: 442 independent numerical/gradient/causality/continuation and initialization checks; raw records in `evidence/audit_original_results.json`.
- All 12 variants: finite forward/backward, paired initial weights, causality, arbitrary-chunk/token continuation, active slow-state restoration, bus reset, original wrapper and slow-subgraph parity. See `evidence/combined_models_checks.json`.
- Runtime: logical versus retained storage, compact-clone ownership and 36 raw/compact continuation comparisons; `evidence/runtime_cpu.json` records an untrained single-thread CPU engineering profile, not trained quality.
- Resumable training: exact optimizer/model/RNG recovery fixtures and development-data isolation. See `test_training.py` and its evidence receipt.
- Semantic scoring: exact bytes, strict whole-family success, declared stopping rule and halfway serialization. Eight adapter tests passed; no semantic benchmark result is implied.

The recovered original 001 CPU training screen is recorded separately in `evidence/original_001_screen.json`. It uses a different schedule and an initialization confound in dense_small. Those records are preserved, never pooled with 002. The original run is [47670802941](https://github.com/FPC-effortless/cdl-attention-experiment/actions/runs/47670802941).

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

The live interactive GPU notebook is [COG Walsh 002](https://molab.marimo.io/notebooks/nb_Sp7mBGJvo5tVWuWsoMVwmN). Its source pin, measured GPU checks and actual training status are recorded in subsequent evidence receipts; configuring a GPU is not counted as a completed fit. MoLab's ordinary runtime files require a supported cache/export for persistence.

## Interpret the outcome

`analyze.py` verifies paired exposure/sample hashes and reports every required seed, missing fits, paired relative BPB differences and uncertainty. It cannot mark an incomplete prefix as passing the full-budget noninferiority criterion. A 1% BPB margin is a language-loss decision rule, not a definition of intelligence. `semantic_eval.py` requires a separately frozen development fixture with provenance, task-appropriate answer format and strict family scoring.

Both weight storage and the remaining state must be reported. Walsh/Band have 277,926 stored parameters; the combined variants have 294,040 versus Native HH's 1,077,504. Compression leaves native state dimensions unchanged; slow state and the bus add state. The CPU engineering screen already reveals that the bus can substantially slow prefill. It must earn that cost through an actual measured benefit.

No production merge, deployment, external outreach or new paid-compute purchase is part of this change.
