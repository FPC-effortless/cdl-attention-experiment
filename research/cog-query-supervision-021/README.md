# COG query supervision 021

**Completed 4 December 2026: all 36 GPU fits and independent replay verified.**
This COG configuration failed the frozen competence requirement. Matched
attention with 5% and 100% contributor supervision passed and was faster in
the measured implementation. Read the [result and interpretation](RESULT.md),
[complete accuracy tables](RESULTS.md), [independent review](evidence/final-review/INDEPENDENT_RESULT_REVIEW.md)
and [verified checkpoint archive](evidence/checkpoint-parts/README.md).

Runnable continuation of the source-pinned UNIFIED-020 compound-read result.
The study tests tokenized queries at three contributor-supervision levels,
with packed prefix records held fixed. COG, plain delta, GRU and two-head
attention receive the same inputs, label budget and training histories.

- [Protocol](PROTOCOL.md): 36 fits, 3 seeds, 2,700 updates per fit.
- [Data](data.py): independent oracle, disjoint splits, exact sparse-label masks.
- [Models](models.py): source-derived COG and matched controls.
- [Training](train.py): CUDA-required scientific matrix, restored prediction replay.
- [Benchmark](benchmark.py): whole-request latency, real state backing and restore.
- [Analysis](analyze.py): rejects incomplete or mismatched evidence.
- [Report](report.py): all seeds and panels, paired supervision contrasts, and measured cost tables.
- [Archive](archive_results.py): exact worker-envelope validation and reproducible checkpoint parts.
- [Private GPU launcher](launch/README.md): two workers, one job, once-only transfer.

The original recovered source files in `vendor/` are preserved unchanged.
This experiment is a developmental query-readout study, not a COG-040 release
or a claim of raw-language memory competence.

## Verify

```bash
python -m pytest test_data.py test_models.py test_training.py test_archive_results.py launch/test_launch.py
```

## Actual CUDA admission and execution

The private launcher performs calibration on both devices and starts the
two fixed shards only if the complete planned exposure fits its budget.
For an already provisioned authorized CUDA environment:

```bash
python train.py --calibrate --device cuda:0 --shard-index 0 --shard-count 2 --output calibration/0
python train.py --matrix --device cuda:0 --shard-index 0 --shard-count 2 --output results/0
```

Use the corresponding shard 1 on `cuda:1`. The launcher makes the admission
decision across both calibrations; the direct command above by itself is not
evidence that the complete two-shard study was admitted.

```bash
python analyze.py results/0 results/1 --output results/summary.json
```

Fit status, result counts and qualification are separate. Engineering checks
and calibration updates never count as scientific fits.

## Complete result reporting and custody

After downloading the exact provider version, preserve its worker directory
unchanged. The worker envelope includes bytecode files: use `python -B` or
`PYTHONDONTWRITEBYTECODE=1` for local replay, and write derived reports outside
that directory.

```bash
python -B report.py /path/to/evidence/shard_0 /path/to/evidence/shard_1 --output-dir /path/to/new-report
python -B archive_results.py --workdir /path/to/cog_query_supervision_021 --output /path/to/new-archive --build-receipt /path/to/BUILD_RECEIPT.json --launch-reconciliation /path/to/RECONCILED_LAUNCH.json --provider-driver /path/to/provider_source/run.py
```

The report requires the complete 36-fit matrix and validates the raw timing
samples before aggregation. The archiver also supports verified partial or
failed outcomes and does not infer scientific acceptance. Its manifest claims
local integrity only; remote custody requires publishing the parts and reading
their actual remote bytes back to verify the full archive.

That readback passed for this run; see [REMOTE_CUSTODY.json](evidence/REMOTE_CUSTODY.json).
The [execution record](evidence/EXECUTION.md) preserves actual T4 admission,
completion, retrieval recovery and the distinction between accepting the
experimental record and qualifying the COG configuration. No further provider
run is scheduled by this closeout.
