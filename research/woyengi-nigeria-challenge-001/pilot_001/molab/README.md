# Nigeria Challenge Pilot 001: interactive MoLab fallback

`interactive_pilot.py` is a standalone marimo notebook containing the same three
public inputs as the accepted Kaggle attempt. It implements a separate MoLab
execution wrapper. The Kaggle driver, metadata, launch records and original
study contract are unchanged.

**Initialization executed; model inference not started by the operator.** A MoLab
notebook was created and its CUDA discovery cell passed on an RTX PRO 6000 with
94.97 GiB, PyTorch 2.11.0+cu130 and CUDA 13.0. This did not qualify NF4 model loading.
The later interrupted Kaggle sign-in and unavailable execution connection left
current GPU allocation and shutdown unverified. See the [execution checkpoint](../EXECUTION_STATUS.md)
and [operator observation](../OPERATOR_OBSERVATION_20261206.json) for evidence limits.
The bundled admission template remains deliberately non-admitting; fresh original-job
reconciliation and current GPU qualification are required before inference.

## When this fallback may run

The root operator must first reconcile the exact original Kaggle attempt:

| Identity | Required value |
|---|---|
| Reference | `eweewee2/woyengi-nigeria-pilot-001-20261206-38f6e325e715` |
| Kernel ID | `150011758` |
| Version | `1` |
| Driver SHA-256 | `6ced946d76e30b547a3fb078ee3c421e9e577182cbbd45f3d5ca756a35a83bf8` |

`QUEUED`, `RUNNING`, `CANCEL_REQUESTED`, unavailable status and uncertain identity
do not admit fallback inference. This notebook neither queries nor cancels Kaggle.

For a `COMPLETE` original, recover and analyze its outputs first. **Usable original
results end this fallback path.** Do not duplicate a completed usable baseline.
Fallback requires assessed unusable or incomplete output and an understood cause.
For `ERROR`, assess recoverable evidence and understand the failure before another
run. An explicitly observed `CANCEL_ACKNOWLEDGED` can admit fallback after assessment
of any partial evidence; this notebook does not request that cancellation.

## Operator admission receipt

`ADMISSION_TEMPLATE.json` is a schema template, not evidence. It contains false or
null attestations and cannot enable Run. Do not substitute a guessed terminal
state. After a real read-only observation, the root operator prepares a separate
compact receipt and its exact SHA-256. The notebook requires both the uploaded
bytes and the separately supplied digest.

The receipt requires exact identity, confirmed free MoLab GPU access, no paid
compute, a UTC observation no more than 24 hours old, and the hash of the retained
root provider-observation receipt. It also requires `original_outputs_assessed`
to be true and `original_results_usable` to be false.

| Observed original status | Allowed fallback reason | Additional condition |
|---|---|---|
| `COMPLETE` | `original_incomplete` or `original_unusable` | `failure_cause_understood` is true |
| `ERROR` | `original_failed`, `original_incomplete` or `original_unusable` | `failure_cause_understood` is true |
| `CANCEL_ACKNOWLEDGED` | `confirmed_cancellation` | Cancellation must be an actual provider observation |

The notebook rejects unknown fields, including credential or URL fields. Receipt
uploads are limited to 16 KiB. Keep authentication credentials and unrelated
provider inventory outside this public notebook.

**Trust boundary:** the receipt is an operator attestation tied to exact bytes.
Its hash supplies integrity, not a provider signature. The public notebook has no
Kaggle credentials and does not independently authenticate the original provider
observation. The root retains that evidence and is responsible for its truth.

## Interactive operation

1. Open `interactive_pilot.py` in MoLab through its notebook UI or supported GitHub
   mirroring workflow. It is self-contained; companion source files are not needed
   at runtime. Authenticate through the normal secure provider workflow.
2. Use the notebook specifications control to attach the offered **free** GPU.
   The read-only qualification cell requires one visible CUDA GPU with at least
   15 GiB. It records the actual device, memory, compute capability, Torch and CUDA
   versions. It does not load a model or claim NF4 compatibility.
3. Complete the original-job reconciliation and output assessment above. Upload
   the real compact admission receipt and enter its digest. The notebook validates
   it; a receipt for an active or usable original attempt remains blocked.
4. Select **Run both frozen baselines**. Work runs in the foreground of the
   interactive cell. Keep the notebook open. Built-in cell interruption triggers
   cleanup of owned descendants; no SSH, proxy, detached service or alternative UI
   is started.
5. Inspect the progress and per-language result tables. Download the current ZIP
   checkpoint while available, and download final evidence after completion. The
   separate recovery button also works after an interrupted cell.

The notebook creates exactly one attempt directory, `nigeria_molab_pilot_001`, in
its current workspace. The directory is created exclusively before dependency
installation or inference. A second Run is refused. Preserve and assess an existing
attempt instead of deleting its record to rerun.

MoLab documentation describes notebooks as public but undiscoverable. This
package contains public source/data only. Sharing its notebook does not establish
private execution or permission to include private evaluation data.

## Frozen inputs and model identities

| Input | SHA-256 |
|---|---|
| `run_baseline.py` | `2983f901ef8f02838ac54f77ea50ffeb1f11962d0fc7b3e71963d4f044d2a81d` |
| `pilot_dev.jsonl` | `60c29ebc5a058d10e1c0aaf27cfdf648993392f73604c51a2cba7c0d10e739fd` |
| `model_pins.json` | `e3c6541995da588ba8b367a2a54d1bc15939dc407955c38838b95cd26589a39c` |

| Model | Immutable revision |
|---|---|
| `Qwen/Qwen3-1.7B` | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| `hypaai/Hypa-Llama3.1-8b-SFT` | `030c33bcd2f181750324395f419b6050f39a7cff` |

The build reads the original local files, checks those hashes, and embeds their
UTF-8 bytes. Runtime extraction checks the same hashes. No model code, weights,
dataset rows, prompts or scoring implementation are changed by this wrapper.

## Execution contract

| Setting | Value |
|---|---|
| Execution | Interactive foreground cell with waited child processes |
| Training | None; frozen runner inference only |
| Placement | Sequential models on `cuda:0`; exactly one visible CUDA GPU |
| Quantization | NF4 with FP16 compute, matching the frozen runner flags |
| Model time | 650 seconds per model, including loading and inference; cleanup/reporting adds bounded overhead |
| Combined experiment | At most 1,800 seconds targeted by the foreground supervisor, including bootstrap; reserve 60 seconds for finalization |
| Bootstrap | At most 300 seconds |
| Panel | The same 48 development examples, same order and seed |
| Token limits | 1,024 input / 8 new tokens per example; 49,152 input / 384 reserved new tokens per model |
| Repetition | One attempt per notebook workspace; no automatic retry |

The model worker is stopped at its budget. Owned descendants are tracked with
PID start identities, terminated and checked before the next model. The frozen
runner uses a separate OS session for its bounded worker cleanup; that worker is
waited by the foreground supervisor and is not a detached background service.
A model is not started unless enough combined time remains for its original
budget plus cleanup and finalization. Failure to clean up blocks the next model.

The combined limit is an application experiment limit. It does not close the
MoLab provider session, guarantee survival of a provider hard kill, or establish
a billing duration. The operator must stop the GPU session when finished. Missing
final evidence remains incomplete.

Exact packages are installed as wheels into a temporary target with `--no-deps`:

```text
transformers==4.57.3
accelerate==1.12.0
bitsandbytes==0.48.2
safetensors==0.7.0
huggingface-hub==0.36.0
tokenizers==0.22.1
```

The wrapper preserves the image's Torch/CUDA installation and does not upgrade
them. It uses image `pip`, or image `uv` if pip is absent. Actual target versions
are checked and recorded. Missing transitive image dependencies or unsupported
GPU/Torch/bitsandbytes combinations cause a recorded failure, not an unreviewed
environment upgrade. GPU compatibility remains an actual execution qualification.

## Evidence and interpretation

The scoped ZIP includes protocol, admission and attempt receipts; hardware and
dependency provenance; exact input sources; per-model supervisor statuses/logs;
per-example records; progress, reports and predictions; and caught failure types.
It excludes caches, model weights, credentials, arbitrary files and symlinks.
Snapshots are limited to 16 MiB per member and 64 MiB total. The ZIP manifest
hashes the exact byte snapshots written into that ZIP, including partial logs.

Progress checkpoints are produced during foreground waiting and after each
model. A per-language table displays the frozen runner's reported metrics without
introducing another scorer. Coverage, invalid generations, errors and unsupported
choice scoring remain explicit in the raw reports.

MoLab hardware is recorded as observed; no T4 identity or equivalent throughput is
asserted. The runner's forward timing hooks include synchronization/instrumentation
overhead and are not serving latency or end-to-end time to first token. These are
development results, not held-out competitive wins or a trained Woyengi model.

## Local verification

Build and validate without provider access or model execution:

```bash
python build_interactive.py
python -m unittest -v test_interactive.py
uvx --from marimo==0.26.0 marimo check --strict interactive_pilot.py
```

`LOCAL_CHECKS.json` records the actual results and checked file hashes. Constructed
receipts in the tests are fixtures; they do not establish a real terminal provider
state or free GPU allocation.

## Official references checked December 6, 2026

- [MoLab compute, limits and interactive workflow](https://docs.marimo.io/guides/molab/)
- [MoLab use restrictions, updated December 4, 2026](https://marimo.io/pages/molab/restrictions)
- [Supported agent pairing](https://docs.marimo.io/guides/generate_with_ai/marimo_pair/)
- [Run-button gating](https://docs.marimo.io/api/inputs/run_button/)
- [File-upload interface](https://docs.marimo.io/api/inputs/file/)
- [Download interface](https://docs.marimo.io/api/media/download/)
- [Notebook checker](https://docs.marimo.io/cli/#marimo-check)
