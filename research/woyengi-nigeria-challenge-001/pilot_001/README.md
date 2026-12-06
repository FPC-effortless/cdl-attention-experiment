# Nigeria Challenge — baseline pilot 001

Prepared 6 December 2026. **Frozen inference pilot; consult execution receipts and the results report for observed status. No training or Woyengi model win is implied.**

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

Execution outputs, analysis and a results report will be added after recovery. A build receipt with `submitted: false` describes the build-time fact; later launch receipts are the authority for submission state.

## Interpretation rules

Do not train on these examples, change the frozen prompt/parser after seeing scores, treat translations as independent questions, or call a small development-panel difference a competitive win. Public benchmark contamination cannot be ruled out. A future protected evaluation needs broader topics, new source questions, native-language review, and an untouched test set.

First-forward and subsequent decode timings are cold, instrumented diagnostics with CUDA synchronization. They are not service latency, time to first token, energy, mobile runtime, or cost per correct customer session. Load/download time and full generation time remain separate.

All code and evidence in this directory is specific to this inference pilot. Earlier research and its execution contracts remain unchanged in their original directories.
