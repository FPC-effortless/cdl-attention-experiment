# COG-EFFICIENCY-002: compact state and one-token CPU inference

This study follows [COG-EFFICIENCY-001 / PR 160](https://github.com/FPC-effortless/cdl-attention-experiment/pull/160), pinned at `8ae1285541fbdfe58027883855599e3e59878ab9`. It tests inference implementation changes on the **original trained checkpoints**, with unchanged COG, GRU and GQA controls. No model is retrained.

The measured `liquid` COG is the `CCMSCMCSCMCS` hybrid: six convolution layers, three COG memory layers and three sliding-attention layers. This study does not relabel it as attention-free Native COG.

## Measured outcome

The completed primary run reduces 1,024-token-prompt decode latency from **4.581 to 3.461 ms/token** and retained prefill state from **2,726.625 to 304.5 KiB**. GRU remains faster at **1.662 ms/token**. All required parity gates pass. See [REPORT.md](REPORT.md), the [independent audit](AUDIT.md), and [raw primary results](results/primary/RESULTS.md).

## Why the changes are needed

The original COG returned small views that retained larger backing allocations. In `Conv.forward`, a batch-one tail slice can already be contiguous, so `.contiguous()` need not copy it. In the affine scan, `y[:, -1]` can retain the final 64-token temporary block. `storage_stats` counts these backing allocations; logical shape alone misses them.

Most excess prompt backing storage is released on the first decode step. Therefore compaction and sustained decode latency require separate evidence. The original model also invokes sequence-oriented scans and a triangular solve for one-token inference, and dispatches six small depthwise convolutions per decode step.

## Implementation and ablations

The original model and original diagnostic files remain byte-for-byte intact. `optimized_runtime.py` supplies isolated, explicitly inference-only candidates through `make_variant(reference, variant)`. The returned model keeps the original parameters, checkpoint names, state schema and vocabulary projection behavior. It does not modify the reference model or globally replace its functions.

| Candidate | Change |
|---|---|
| `compact` | Original arithmetic with explicit compact copies of returned state |
| `recurrence` | Compaction plus direct one-token affine and delta updates |
| `conv` | Compaction plus a direct one-token depthwise convolution |
| `combined` | Compaction and both one-token specializations |

For one token, the scan is simply `a * state + (1 - a) * z`. The delta update's unit-triangular 1×1 solve is the identity; the specialization retains the original FP32 casts and update/read order. The convolution uses the same seven cache/current values and weights, but can round differently from the original convolution backend. These changes must pass the original absolute tolerance of **2e-4**, with no relative tolerance. Compaction-only additionally requires exact reference values.

Full and multi-token inference retain the original sequence arithmetic. This is an opt-in runtime; it is not a new trained architecture or a replacement training implementation. GPU and energy behavior are untested.

## Evidence and acceptance

Read `protocol.json` for the frozen comparison and `preserved_parent_files.json` for the original source/evidence hashes. The runner verifies the parent evidence archive and its enclosed original timing file before executing. It verifies every timed checkpoint against its training receipt, source, metrics and corpus hashes, and checks that code and parent files remain unchanged during the run.

The primary comparison uses nine unique checkpoint weights (Liquid COG, GRU and GQA, three seeds each), seven runtime entries, four prompt lengths, two warmups, ten measured repetitions, and 32 teacher-forced decode tokens. All 21 original checkpoint artifacts were recovered and hash-verified; custody verification is distinct from the nine checkpoints selected for fresh timing.

Qualification includes:

- The original `check_model` full/chunk/single-token, causality, finite-output and state-restoration gates.
- Explicit candidate-versus-original logits and state comparisons at every prompt length.
- Continuation from full and chunked state, cross-runtime state handoff, exact compaction-only values, and caller-state ownership checks.
- Exact 32-token greedy continuation agreement.
- Exact serialization/resume, both grouped and single-token, with prefill and post-decode state file sizes.
- Original `storage_stats` and `compact_clone`, with total and per-layer retained storage after prefill, one decode and 32 decode tokens.

Prefill, chunk256 prefill and decode all include per-call cloning. Model construction is measured separately. Profiling and storage diagnostics run outside timing. Every architecture sees identical held-out token sequences within a paired block. All models project all vocabulary logits at all input positions, as in the original benchmark.

## Reproduce locally

Use Python 3.12, PyTorch 2.10.0 CPU and NumPy 2.3.5. The original weights and corpus are dependencies in [training run 46564856445](https://github.com/FPC-effortless/cdl-attention-experiment/actions/runs/46564856445); they are not duplicated in this source/results package. Artifact IDs and hashes are preserved in `results/artifact_metadata.json` and `results/artifact_verification.json`. GitHub artifact availability is subject to its retention dates.

From the repository root:

```bash
python3 -m venv .venv
.venv/bin/pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install numpy==2.3.5
gh run download 46564856445 --repo FPC-effortless/cdl-attention-experiment \
  --pattern 'nano-liquid-*' --pattern 'nano-gru-*' --pattern 'nano-gqa-*' \
  --pattern 'nano-shared-corpus' --dir artifacts
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python -m unittest discover \
  -s research/cog-efficiency-001 -p 'test_checks.py' -v
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python -m unittest discover \
  -s research/cog-efficiency-002 -p 'test_runtime.py' -v
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python research/cog-efficiency-002/run_study.py \
  --artifacts artifacts --out efficiency002-results
.venv/bin/python research/cog-efficiency-002/aggregate.py efficiency002-results
```

The output directory must not already exist. A shorter `--smoke` run is explicitly labeled exploratory and cannot replace the full campaign. The GitHub workflow runs utility tests on this branch; the full checkpoint comparison requires manual workflow dispatch.

To use the runtime from a script, add the original model and the `cog-efficiency-002` directories to Python's import path, load the original checkpoint into its original `Model`, then call:

```python
from optimized_runtime import make_variant
optimized = make_variant(reference.eval(), 'combined')
with torch.inference_mode():
    logits, state = optimized(prompt_ids, carry=True)
    next_logits, state = optimized(next_token_ids, state, carry=True)
```

## Interpretation boundaries

Use the fresh same-host ratios for optimization claims. Do not divide these new timings by the historical run's timings. Pooled token medians and median paired-trajectory ratios are different summaries and are labeled separately. Bootstrap intervals describe within-run variability across matched timing blocks, not population-level hardware uncertainty.

Tensor backing storage is not process RSS, allocator reservation or peak working memory. This study does not reuse the original disqualified `ru_maxrss` observations or infer a process-memory reduction from compact tensors. The original A1 correction remains preserved.

The checkpoints retain their original weights and training exposure. Original TinyStories quality values remain historical checkpoint metadata; this campaign does not remeasure dataset-level language loss. Contexts above 256 test systems behavior outside the training window, not demonstrated long-context comprehension. No GPU speed, energy saving, training improvement, larger-scale advantage or production readiness is established by CPU timing alone.
