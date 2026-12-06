# Nigeria Challenge Pilot 001 — Kaggle runbook

## Contract and status

This is a **new** inference-only job. It reuses the identity, quota, timeout and recovery ideas from the completed COG-021 launcher; that study and its original contract are unchanged.

The prepared bundle has not been submitted by the tooling author. The root operator owns live provider inspection, authorization context and any actual submission. A successful local check does not establish GPU/model compatibility or scientific performance.

| Setting | Frozen value |
|---|---|
| Kaggle target | `eweewee2/woyengi-nigeria-pilot-001-20261206-38f6e325e715` |
| Driver SHA-256 | `6ced946d76e30b547a3fb078ee3c421e9e577182cbbd45f3d5ca756a35a83bf8` |
| Provider budget | 1,800 seconds; two allocated T4s; conservative ceiling 3,600 GPU-seconds |
| Actual model placement | Sequential runs on `cuda:0`; second allocated GPU is unused |
| Privacy/network | Private kernel; internet enabled for public model/dependency downloads |
| Training | None; no optimizer or weight updates |
| Quantization | Both models NF4, FP16 compute, no double quantization |
| Per-model budget | 650 seconds including load and inference; supervisor allows 20 seconds for reporting |
| Bootstrap budget | At most 300 seconds |
| Outer deadline | 1,680 seconds from driver start, retaining 120 seconds inside the requested provider cap |
| Data | Exactly 48 fixed development examples; no hidden or protected test data |
| Credentials | External configured Kaggle SDK only; no credential file or token is bundled |

Kaggle may end the VM before all code-level cleanup or artifact finalization can run. An absent final receipt remains incomplete. The provider timeout is the outer allocation control; application elapsed time is not a billing receipt.

## Exact inputs

Only these three files are embedded in the UTF-8 worker payload:

| File | SHA-256 |
|---|---|
| `run_baseline.py` | `2983f901ef8f02838ac54f77ea50ffeb1f11962d0fc7b3e71963d4f044d2a81d` |
| `pilot_dev.jsonl` | `60c29ebc5a058d10e1c0aaf27cfdf648993392f73604c51a2cba7c0d10e739fd` |
| `model_pins.json` | `e3c6541995da588ba8b367a2a54d1bc15939dc407955c38838b95cd26589a39c` |

Models are fetched at these immutable revisions:

- `Qwen/Qwen3-1.7B`: `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`
- `hypaai/Hypa-Llama3.1-8b-SFT`: `030c33bcd2f181750324395f419b6050f39a7cff`

The wrapper enforces these identities and order. The runner sets `trust_remote_code=False` and requires CUDA.

## Dependencies and image

The inherited verified image identity is:

```text
gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf
```

Exact dependency wheels are installed from public PyPI into an attempt-local target:

```text
transformers==4.57.3
accelerate==1.12.0
bitsandbytes==0.48.2
safetensors==0.7.0
huggingface-hub==0.36.0
tokenizers==0.22.1
```

Release existence was checked; actual compatibility remains a GPU admission observation. Installation uses `--no-deps` to preserve image Torch/CUDA. Common transitive dependencies are image-provided, so this is not a claim of a fully locked Python environment. The worker captures image/runtime and target package versions. It does not upgrade Torch or fall back to CPU.

Model caches and dependency files live under a fresh temporary directory outside captured output. Hugging Face implicit authentication is disabled; the worker uses a new HF cache and forwards only a narrow environment allowlist. It never copies a home directory or captures the whole environment.

## Commands

From this directory, verify the already prepared bundle:

```bash
python launch_kaggle.py --bundle kaggle_prepared --expected-run-sha256 6ced946d76e30b547a3fb078ee3c421e9e577182cbbd45f3d5ca756a35a83bf8
```

That default action does not import Kaggle, authenticate or make a provider call.

Optional live read-only admission check using externally configured credentials:

```bash
python launch_kaggle.py --bundle kaggle_prepared --expected-run-sha256 6ced946d76e30b547a3fb078ee3c421e9e577182cbbd45f3d5ca756a35a83bf8 --inspect
```

Only the root operator should submit the reviewed new job:

```bash
python launch_kaggle.py --bundle kaggle_prepared --expected-run-sha256 6ced946d76e30b547a3fb078ee3c421e9e577182cbbd45f3d5ca756a35a83bf8 --submit
```

The script rechecks the live provider immediately before submission. It saves an exclusive, fsynced attempt identity both in `launch_attempts/` and in the prepared bundle **before** the provider mutation. Any uncertain response leaves these records in place. Never delete or edit attempt records to bypass duplicate refusal.

The reviewed local SDK versions are `kaggle==2.2.5` and `kagglesdk==0.1.39`. The launcher also checks the hashes of the installed submission, service and HTTP-client source files. Their inspected path performs one SaveKernel call via a plain Session.send, without a submission retry loop. A changed SDK fails closed until reviewed.

## Unknown provider state

Inventory is fully paged and considered in memory. Receipts retain counts and quota, not unrelated private notebook references.

HTTP 404 statuses remain **unavailable/unknown**, never silently relabeled terminal or idle. Historical unavailable identities can coexist with a new request only when current reserved GPU time is exactly zero, current free quota covers all 3,600 allocated GPU-seconds, fewer than two possibly GPU-active saved kernels are observed, and the fresh exact target is absent from a complete owned search. Other unclassified provider errors stop admission.

The API reports latest saved versions; older or interactive sessions are not fully enumerated. The provider remains the final slot authority. This uncertainty is recorded explicitly.

## Exact version-1 reconciliation

After an accepted or uncertain submission, inspect the same target; do not create another version:

```bash
python launch_kaggle.py --bundle kaggle_prepared --expected-run-sha256 6ced946d76e30b547a3fb078ee3c421e9e577182cbbd45f3d5ca756a35a83bf8 --reconcile
```

This is read-only at the provider. It requests version 1 and checks source SHA-256, target, version metadata, private/GPU/internet settings, machine shape and image. It writes a new local reconciliation receipt. A missing or incompatible field prevents confirmation; it does not trigger a retry or cancellation.

## Recovery artifacts

The provider output directory is `/kaggle/working/nigeria_pilot_001/`:

- Exact job and three input sources.
- Host environment, dependency install receipt/log and actual target package versions.
- Separate Qwen and Hypa result directories, retaining per-example records as each is produced.
- Separate supervisor logs and per-model execution status.
- `OUTPUT_MANIFEST.json` with scoped file hashes and `evidence.zip`, rebuilt after each model and on ordinary timeout/failure handling.
- `host_error.json` on a caught host failure; exception type is retained without provider authentication text.

The runner starts its model worker in a separate session. The wrapper tracks descendant PIDs with process-start identities, terminates leftover descendants, and refuses to start the next model if cleanup is incomplete.

Retrieve all provider output pages for this exact version and verify the output manifest before interpreting results. Preserve partial files and the original failure receipts. Completed development inference is not a held-out competitive win, a trained Woyengi model, an energy benchmark, or a production qualification.

## Local verification performed

The following constructed checks passed without provider access or model inference: frozen-source/default verification, installed SDK source hashes, unavailable-identity accounting, paid-scaling and nonzero-reservation guards, exclusive durable uncertain-attempt records, duplicate refusal, version-1 `/code/` response normalization, driver tamper rejection, and timeout cleanup of a real detached descendant process.

The root operator must record actual provider and GPU results separately.

## Accepted identity and reconciliation compatibility correction

The root operator reported acceptance at `2026-12-06T11:25:56Z`: kernel ID
`150011758`, version `1`, for the exact target and driver above. The recovery
helper pins this kernel ID in addition to the target, version and source hash.

After the original tooling freeze, the installed SDK was found to require a
string argument for `_kernel_version_label`. The local reconciliation call was
corrected from integer `1` to string `"1"`; this produces `v1`. This changes only
the local reconciliation call. The submitted driver, metadata, inputs, study
contract and already-started single submission are unchanged. The original
`KAGGLE_LOCAL_CHECKS.json` remains the historical record of the exact files it
checked. `KAGGLE_COMPATIBILITY_ADDENDUM.json` records the correction and subsequent
recovery checks with their checked file hashes.

## Read-only exact-version recovery

Run the local verification without authentication or provider access:

```bash
python recover_kaggle.py --bundle kaggle_prepared
```

Retrieve the accepted version into a **new** local directory:

```bash
python recover_kaggle.py --bundle kaggle_prepared --destination recoveries/version1_001 --recover
```

The helper never submits, updates, cancels or reruns a kernel. Every source,
status and output request explicitly selects `v1`. It checks kernel ID
`150011758`, target, source hash, current version, private/GPU/internet settings,
machine shape and image before and after recovery. A later current version
causes refusal; it does not fall back to latest.

Output-list pagination follows the provider cursor to its end, with a maximum
of 20 pages and 256 listed files. Only the known `nigeria_pilot_001/` artifact
paths are downloaded. Model weights, caches, unrelated files and unknown paths
are excluded. An individual file is limited to 16 MiB, the output manifest to
1 MiB, and total received output bytes to 64 MiB. The loop has a 600-second
deadline and individual storage reads use connection/read timeouts of 10/30
seconds. A storage redirect or an unexpected storage host is refused. Signed
storage requests receive no Kaggle credentials, cookies or netrc settings.
Signed URLs and pagination tokens stay in memory and are not serialized or
printed. Provider failure-message text is replaced with its length and hash.

The destination is created exclusively with private permissions. Existing
directories are refused. Raw scoped outputs and bounded provider logs are
retained locally; the script prints only a small status summary. The raw ZIP
is preserved and checked for safe membership, byte limits and manifest hashes,
without extraction. Interrupted downloads remain explicitly named `.partial`.

Each recovery writes:

- `RECOVERY.json`: exact target/version identity, provider status before/after,
  pagination completion, bounded download results, hash checks and typed errors.
- `provider/status_before.json` and `provider/status_after.json`, plus distinct
  bounded provider log snapshots when the output API supplies them.
- `outputs/nigeria_pilot_001/`: raw allowed artifacts, preserving their relative
  paths and the provider's manifest and ZIP.
- `LOCAL_MANIFEST.json`: SHA-256 and byte counts for the local recovery evidence,
  including retained partial files; the manifest excludes itself.

Exit `0` means terminal provider status and coherent scoped artifact custody.
It does **not** assert that the provider job or model evaluation succeeded:
an `ERROR` job can still have fully recovered evidence. Exit `3` means a partial
or unverified snapshot; exit `2` means local admission/authentication or setup
failed. Read `RECOVERY.json` and the model reports before interpreting results.
For a later read, select another fresh destination such as
`recoveries/version1_002`. There is no automatic retry or wait loop.

Constructed recovery checks exercised exact identity and two-page retrieval,
signed-URL/cursor privacy, fresh destination refusal, path and transport scope,
byte limits, manifest tamper detection and latest-version drift rejection. They
used fake provider responses and local bytes, with no live provider calls and
no model inference. Actual provider recoverability remains an observed result
for the root operator to record.

