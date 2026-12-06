# Nigeria Challenge — baseline pilot 001

Prepared 6 December 2026. **Frozen inference pilot; consult execution receipts and the results report for observed status. No training or Woyengi model win is implied.**

The [execution checkpoint](EXECUTION_STATUS.md) records a last observed queued original and a now unknown current provider state. No model outputs have been recovered or verified. MoLab CUDA discovery succeeded, but the operator did not start fallback inference. The later interruption left current resource and shutdown states unverified. The dedicated recovery watch remains paused.

## Submitted execution

Kaggle accepted the job at **11:25:56 UTC on 6 December 2026** as kernel `150011758`, version **1**, under `eweewee2/woyengi-nigeria-pilot-001-20261206-38f6e325e715`. Exact saved-source and private GPU metadata reconciliation passed. The [launch receipt](kaggle_prepared/LAUNCH_RECEIPT.json) records acceptance; subsequent timestamped status observations record progress. Acceptance is not evidence that inference completed.

The preparation snapshot is commit [`77a07d67c9febdbc197ff19ef2a507df3b8110c1`](https://github.com/FPC-effortless/cdl-attention-experiment/commit/77a07d67c9febdbc197ff19ef2a507df3b8110c1). A later SDK string-argument correction affects read-only reconciliation tooling only; the submitted worker's bytes are unchanged. See `KAGGLE_COMPATIBILITY_ADDENDUM.json`.

## Purpose

Run actual GPU inference on a compact global checkpoint and one named Nigerian-language competitor before choosing an adaptation target. Qualify model loading, language-dependent tokenization, output formatting, and measured resource use. This does not rank every Nigerian model or establish customer-support performance.

| Item | Frozen choice |
| --- | --- |
| Compact baseline | `Qwen/Qwen3-1.7B` at `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| Nigerian baseline | `hypaai/Hypa-Llama3.1-8b-SFT` at `030c33bcd2f181750324395f419b6050f39a7cff` |
| Data | `masakhane/afrimmlu`, pinned validation files only |
| Panel | 48 records: 12 each in English, Hausa, Igbo and Yoruba |
| Independent source questions | 12, with four translated versions each |
| Hardware | Kaggle T4 allocation; sequential models on `cuda:0` |
| Precision | NF4 weights, float16 compute; no full-precision equivalence claim |
| Generation | Greedy, up to 8 new tokens, optional Qwen thinking disabled |
| Primary diagnostic | Strict generated A–D answer, invalid outputs counted as incorrect |
| Separate diagnostic | A–D next-token argmax, only where token boundaries validate |
| Runtime bound | 1,800 provider seconds; conservatively at most 3,600 allocated GPU-seconds for two T4s |
| Training | None |

The Qwen repository label and Hub parameter metadata differ. Use observed unique model parameter count and actual memory measurements; the filename is not a measured parameter count. Neither model is a COG model.

## Evidence map

- `PILOT_DATA_PLAN.md` and `acquisition_manifest.json`: source revision, hashes, validation-only acquisition, deterministic sample, licences, selection limitations.
- `pilot_dev.jsonl`: exact public development examples. References are retained for scoring and never passed into model prompts.
- `model_pins.json`: public access checks and immutable model identities.
- `run_baseline.py` and `test_runner.py`: bounded inference and engineering tests. Fixture tests do not constitute model evaluation.
- `build_kaggle.py`, `kaggle_template.py`, `launch_kaggle.py`, `KAGGLE_RUNBOOK.md`: reproducible private job, dependency pins, submission identity, recovery instructions.
- `kaggle_prepared/`: frozen driver, metadata, build receipt and later submission/reconciliation receipts.
- `provider_preflight.json`: sanitized read-only quota and job-state observation. Historical inaccessible identities remain unresolved, not silently classified as idle.
- `recover_kaggle.py`: bounded recovery tied to the accepted kernel, exact version and worker hash; artifact manifests are checked before analysis.
- `analyze_pilot.py` and `test_analyze_pilot.py`: fixed-panel counts, separately scored generation/choice outputs, model-identity checks and source-question-group uncertainty analysis. Five synthetic tests are engineering evidence only.

Execution outputs, analysis and a results report will be added after recovery. A build receipt with `submitted: false` describes the build-time fact; later launch receipts are the authority for submission state.

The separately prepared [interactive MoLab fallback](molab/) preserves the frozen inputs and runner. Sign-in, notebook creation and CUDA device discovery were observed, but fallback inference was not started. Current GPU allocation is unknown and must be requalified. The original attempt must first be reconciled and its outputs assessed; any fallback timing would belong to the observed MoLab GPU.

## Interpretation rules

Do not train on these examples, change the frozen prompt/parser after seeing scores, treat translations as independent questions, or call a small development-panel difference a competitive win. Public benchmark contamination cannot be ruled out. A future protected evaluation needs broader topics, new source questions, native-language review, and an untouched test set.

First-forward and subsequent decode timings are cold, instrumented diagnostics with CUDA synchronization. They are not service latency, time to first token, energy, mobile runtime, or cost per correct customer session. Load/download time and full generation time remain separate.

All code and evidence in this directory is specific to this inference pilot. Earlier research and its execution contracts remain unchanged in their original directories.
