# Pilot 001 — execution checkpoint

**Recorded 7 December 2026, 00:45 WAT (Africa/Lagos). Current provider state: UNKNOWN. No model outputs have been recovered or verified. No MoLab inference or training was started by the operator.**

## Latest operational observations

The original Kaggle job remains the same accepted kernel `150011758`, version `1`, under `eweewee2/woyengi-nigeria-pilot-001-20261206-38f6e325e715`. No second Kaggle submission or cancellation was performed. Its **last observed** state was `QUEUED`; that historical observation is not a current status.

The latest durable raw recovery remains [version1_005](recoveries/version1_005/RECOVERY.json), recorded at 13:18:20 WAT on 6 December. A later read, `version1_006`, reported `QUEUED` at 12:38:13.679433 UTC (13:38:13 WAT), with zero recovered outputs and no provider errors. Another read, `version1_007`, again reported `QUEUED`, zero recovered outputs and no provider errors; its exact timestamp is not retained. Those two unpublished raw recovery directories became unavailable when the temporary workspace disappeared. Their bytes and hashes have not been reconstructed.

A subsequent recovery invocation, `version1_008`, failed before its command could start. It supplies **no new provider observation**. The original job may have progressed since the last successful read. Current completion, failure and output availability are unknown.

These later observations are recorded separately in [OPERATOR_OBSERVATION_20261206.json](OPERATOR_OBSERVATION_20261206.json). This is an operator account of retained tool outputs, not a recovered raw receipt or provider-signed evidence.

## MoLab hardware was qualified; inference was not started

MoLab sign-in succeeded, the pinned notebook was mirrored and forked, and its initialization cells were run in [the execution notebook](https://molab.marimo.io/notebooks/nb_DXcKwNwV314KAMnaR3ycnV). The source was the published `4b476361e8098c6372ca1717453ab3be8f890aa6` notebook.

The qualification output explicitly reported: **“CUDA device discovery passed. Model and NF4 compatibility will be observed during the run.”**

| Observed property | Value |
| --- | --- |
| Device | NVIDIA RTX PRO 6000 Blackwell Server Edition |
| Displayed GPU memory | 94.97 GiB |
| CUDA compute capability | 12.0 |
| Visible CUDA devices | 1 |
| PyTorch | 2.11.0+cu130 |
| CUDA runtime | 13.0 |

This establishes CUDA device discovery at that observation. It does not establish NF4 loading, model generation, training, sustained allocation or completed cleanup. The operator did not create an admitting receipt or select the inference Run control.

The Kaggle SDK's cancellation method requires a session identifier not exposed by the inspected exact-version metadata/status responses. The kernel ID and version number were not substituted for that identifier. The exact private notebook's browser cancellation route required sign-in; that secure sign-in interaction was interrupted. No cancellation request was made.

After the interruption, the temporary execution workspace and browser helper were unavailable. **Current MoLab allocation and shutdown status are unknown.** Shutdown was not verified, and automatic release has not been assumed. No unrelated notebook was changed.

## What remains ready

| Component | Evidence-backed state |
| --- | --- |
| Baseline data and revisions | Frozen and published |
| Inference runner, recovery and analyzer | Published; earlier engineering checks preserved |
| MoLab wrapper | Published; initialization and CUDA discovery observed |
| Quantized model loading | Unqualified |
| Baseline accuracy, generation timing and memory | Unmeasured in recovered evidence |
| Aya training pack | 1,908 training and 212 development pairs, evenly split across four languages |
| LoRA trainer | Published with masking, bounds and recovery checks; real model training not started |
| Trained Woyengi model or competitive win | Not established |

The historical preparation package remains intact on GitHub. Code and data hashes, prior engineering-check records and original execution contracts remain authoritative for those artifacts. This operational update makes no model-quality claim.

## Recovery watch and next execution gate

A read-only automation inspection confirmed the dedicated recovery watch remains **paused**. Its earlier run could not reach Kaggle/PyPI and lacked the pinned SDK; it did not establish a provider result. No background recovery is currently being promised.

The next action is to regain access to the **same original kernel/version**, verify its source identity and current status, and recover any outputs. If it completed with usable evidence, analyze those outputs. If it is still active, do not duplicate it. A fallback requires a terminal original without usable results, or acknowledged cancellation, followed by fresh qualification of the current MoLab GPU.

When evidence is available, use the frozen analyzer and report coverage, invalid generations, strict answer accuracy and the separate choice diagnostic. Only then decide whether the unchanged parent is a useful basis for the bounded adapter experiment.

The 48-row panel represents 12 source questions translated into four languages. It cannot establish broad Nigerian-language competence, customer-support reliability or superiority over named competitors.
