# COG Query Supervision 021: private two-T4 launch

The one authorized version has completed. All 36 fits, independent inference
replay and remote checkpoint custody are verified; see the [execution record](../evidence/EXECUTION.md)
and [scientific result](../RESULT.md). The commands below document preparation
and are not an instruction to resubmit the completed job.

This directory prepares one private Kaggle job with two child workers. Each worker runs an 18-fit shard on a separate T4. The full matrix is four families (COG, delta, GRU, attention), three auxiliary label fractions (0, 0.05, 1), and three seeds (10007, 10009, 10037): 36 full 2,700-update fits, history batch size 32. The trainer owns the exact ordered partition.

## GPU admission

The provider ceiling is at most 5,400 elapsed seconds, conservatively 10,800 allocated GPU-seconds (3 GPU-hours). This is a ceiling, not a timing estimate or a claim that the study will fit. Both actual T4s independently run the trainer's CUDA calibration before any scientific fit. Each calibration must cover every family at the full history batch shape, with 8 warmup and 24 timed optimizer updates. CPU/CUDA forward and gradient error measurements must be finite and nonnegative; streaming parity must pass. Complete evaluation, checkpoint replay, profiling and checkpoint-writing time is measured for each family on the actual device.

The worker matches the fresh receipt to the frozen source hashes and the actual trainer's canonical shuffled grid. It recomputes training and measured overhead totals from each shard's exact family counts. The required budget must cover `1.3 * (measured training estimate + measured evaluation/replay/profile/checkpoint estimate) + 300` seconds, and must fit the remaining provider time after calibration and a further 180-second outer save reserve. There is no reuse of a calibration from an earlier payload or another shard.

If either device, calibration, shape, family coverage or budget fails, no full shard starts. There is no CPU fallback or automatic shortened fit. Calibration optimizer updates are explicitly separate engineering work, not completed scientific fits. A completed child process is not a qualified scientific result; per-fit completeness, numerical results and independent validation remain necessary.

## Preparation and verification

After all source files and protocol are final:

```bash
python launch/build.py --kernel-ref eweewee2/cog-query-supervision-021-20261204 --output launch/prepared --provider-seconds 5400
python launch/submit_once.py --bundle launch/prepared
```

The build includes only the explicit eight-file source allowlist. It appends the first 12 characters of the source-manifest SHA-256 to the supplied kernel base name and embeds UTF-8 source in one hash-verified self-contained Python script. There are no mounted datasets, kernels or models; the provider internet setting is false. The existing reviewed Kaggle image digest is pinned. Credentials and local authentication paths are never included in the payload.

The default submission command is verification-only and does not import/authenticate Kaggle. After reviewing the frozen driver, an authorized caller can explicitly submit once with `--submit --expected-run-sha256 <reviewed SHA-256>`. No approval receipt is fabricated by this tooling. Configure the Kaggle SDK through its normal external configuration; never place credentials in this directory or source repository.

The launcher reads current account quota and owned kernel statuses immediately before submission, requires paid scaling to be disabled, checks the whole conservative quota allocation, rejects an existing exact kernel, and limits observed potentially GPU-enabled active kernels to fewer than two before requesting this one. All visible inventory pages and an exact-name owned search are read. Inaccessible placeholder rows and missing privacy/GPU fields remain explicitly unknown; they are never filled with SDK default false values. A saved-session HTTP 404 is retained as `NOT_FOUND`, not described as a completed or idle notebook. If those unavailable identities coexist with nonzero GPU reservations, submission is blocked for reconciliation. With zero reserved GPU time, sufficient free quota and no conflicting observed active jobs, the single bounded request may proceed; the provider remains the final authority on available slots. Unexpected status errors still stop submission.

The inventory API reports latest saved kernel versions; it does not establish a complete count of interactive or older concurrent sessions. For a new target the official SDK may conflate a missing slug and an inaccessible private slug. The complete exact-name owned search, source-hash name suffix and exclusive local attempt record prevent blind duplication; the response must confirm version 1. Uncertain outcomes are recorded and never retried automatically.

## Identity and uncertainty

An exclusive attempt ID is saved and fsynced both in `launch/attempts` and the prepared bundle **before** the request. The exact outgoing driver and metadata are staged and rehashed. A successful response is retained with kernel ID, version, URL and source/driver identity. Any uncertain exception leaves both attempt records and an uncertainty receipt. Later runs refuse to resubmit that kernel. Reconcile the existing provider state; do not delete attempt records to get past the guard.

The installed SDK source used for this implementation calls `save_kernel` once; it does not wrap that call in the client's retry helper. Pin and review SDK upgrades before relying on unchanged request semantics.

## Read-only provider inspection

```bash
python launch/provider.py --output /path/outside/repository/cog021-provider-status.json --extra-ref eweewee2/cog-goal-011-semantic-head
```

Keep the complete provider inventory outside the repository because it can name unrelated private notebooks. Only sanitized quota, kernel metadata/status and exception class names are retained. HTTP headers, credentials and raw authentication errors are not recorded. The submission preflight receipt contains counts, quota and the selected target identity; it excludes unrelated notebook references.

## Exact-version result retrieval and archive verification

`download_existing.py` accepts a local approved bundle and read-only provider
credentials configured outside this repository. It requires the exact version-1
reconciliation, reads all output pages, downloads in parallel and verifies the
complete worker envelope and approved source. It cannot submit or modify a job.

```bash
python -B launch/download_existing.py --bundle /path/to/approved-bundle --output /path/to/new-download
```

`collect_existing.py` bounds polling of an explicitly hash-pinned monitor. The
exact monitor used during recovery is preserved as an environment-specific
[source snapshot](../evidence/retrieval/monitor_snapshot.py). The automated
follow-up's separate environment could not retrieve this job; direct collection
from the original environment completed, and the follow-up remains paused.

`verify_remote_custody.py` requires only Python's standard library and public
GitHub access. It checks the immutable published manifest, every archive part,
the reconstructed ZIP and every member. [Archive instructions](../evidence/checkpoint-parts/README.md)
give the exact completed-run command.
