# COG query supervision 021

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
- [Private GPU launcher](launch/README.md): two workers, one job, once-only transfer.

The original recovered source files in `vendor/` are preserved unchanged.
This experiment is a developmental query-readout study, not a COG-040 release
or a claim of raw-language memory competence.

## Verify

```bash
python -m pytest test_data.py test_models.py test_training.py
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
