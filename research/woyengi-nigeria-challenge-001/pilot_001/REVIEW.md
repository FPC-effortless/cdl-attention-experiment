# Independent data and runner review

Reviewed **6 December 2026, Africa/Lagos**, before model results were available. No runner or test code was changed during this review.

**Decision:** no blocking defect was found for the stated bounded, development-only pilot. This is an engineering and data-contract review, not a model-quality result or a guarantee that the target GPU environment will execute successfully.

## Frozen artifacts reviewed

| Artifact | SHA256 |
|---|---|
| `run_baseline.py` | `2983f901ef8f02838ac54f77ea50ffeb1f11962d0fc7b3e71963d4f044d2a81d` |
| `test_runner.py` | `55b0fa7007ed1ee15b92bac707935385ab8459ffacc52b7945a0ef472c179c40` |
| `pilot_dev.jsonl` | `60c29ebc5a058d10e1c0aaf27cfdf648993392f73604c51a2cba7c0d10e739fd` |

## What was checked

- Independently ran `python -m unittest -v test_runner.py`: **9 tests passed**. These are small synthetic engineering fixtures; they import no ML libraries, download no models and run no inference.
- Verified the actual panel hash and runner contract: 48 unique records, four languages, four choices, references A–D and 12 underlying source groups. All source records are AfriMMLU validation rows at the pinned revision.
- Reconstructed every actual prompt from its question and choices and matched all 48 stored prompts exactly. The runner supplies only `row.prompt` to the chat template. Reference labels are used for records and scoring, outside model inputs.
- Inspected strict generation parsing and the separate restricted-choice path. Candidate IDs must preserve the full rendered prompt token prefix and append exactly one distinct token per A–D label. Otherwise choice scoring is explicitly unsupported. First-step raw logits are normalized over those four alternatives only; they are not unconditional answer probabilities.
- Inspected input/output reservations, explicit device controls, exact model revision, disabled remote model code, default offline loading, refusal to overwrite an existing output directory, error limits and the supervisor wall-time termination path. A real hard-timeout/GPU integration test was not run by the reviewer.
- Inspected forward hooks: prefill and later one-token calls are distinguished, other input shapes are retained as other, and hooks are removed after errors. The synthetic fixtures exercise these cases.

## Conditions on interpreting results

1. **Use the complete intended panel.** Rows are ordered by source question, with English/Hausa/Igbo/Yoruba within each group. An early stop selects fewer source questions and can leave unequal language counts. Report coverage, errors, unsupported choice scoring and invalid generations. The runner's completed-example count includes attempts recorded with errors; those errors count as incorrect for strict generation accuracy.
2. **Keep the two accuracy measures separate.** Generated-letter exactness includes instruction-following and output-format compliance. Restricted A–D argmax measures the ranking of those four next-token alternatives. Do not replace one with the other after seeing results or describe conditional choice probabilities as calibrated confidence.
3. **There are 12 underlying questions.** Four translations of each do not make 48 independent observations. Report development point estimates; do not use the language-specific session IDs to assert independence across translations. One error changes a language's 12-item accuracy by 8.33 percentage points. Native-speaker translation review and public pretraining contamination remain unresolved.
4. **Timing is diagnostic.** Root-forward hooks synchronize CUDA at both boundaries, run without warmup and add overhead. They are not production serving latency or end-to-end time to first token. Failed calls, cold initialization, input length, quantization and the measured hardware/software environment must remain visible. A comparison needs the same protocol and matched work.
5. **No competitive claim follows from this pilot.** The panel is for runtime qualification and exploratory capability. It contains general translated knowledge questions, not a validated test of Nigerian cultural competence, customer-service reliability or superiority to named Nigerian systems.

## Licence and acquisition correction

The top-level register now records AfriXNLI as **ambiguous, not cleared**: its Apache-2.0 metadata conflicts with the [original XNLI CC-BY-NC-4.0 licence](https://github.com/facebookresearch/XNLI/blob/main/LICENSE). Four development files were inspected in memory, then excluded before inference; none were retained as a panel or published.

The replacement AfriMMLU validation acquisition is pinned in `acquisition_manifest.json`. Its [pinned README](https://huggingface.co/datasets/masakhane/afrimmlu/blob/96f247619673906ae4c321a3232afc67b98ea57e/README.md) reports Apache-2.0, and [upstream MMLU](https://github.com/hendrycks/test/blob/master/LICENSE) is MIT. Source hashes, the exact deterministic selection, attribution and a validation-only loader are in `PILOT_DATA_PLAN.md`. No protected test data were downloaded or inspected.
