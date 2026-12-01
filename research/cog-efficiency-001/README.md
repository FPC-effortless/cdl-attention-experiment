# COG-EFFICIENCY-001

Does the observed Nano training advantage of Liquid-style COG remain useful when inference, retained state and session recovery are measured?

This study reuses all 21 completed checkpoints from [COG-Liquid-002 run 46564856445](https://github.com/FPC-effortless/cdl-attention-experiment/actions/runs/46564856445), trained from commit `e6db89219a1b18c2a03b49c1568bb4d7b5ba6dfc`. It changes no training or model source. `liquid` is the experimental COG hybrid; `lfm` is our matched LFM-inspired control, not a released Liquid AI checkpoint.

## Frozen comparison

Read `protocol.json` before interpreting results. All seven arms and three training seeds are mandatory. B=1, CPU FP32, two PyTorch threads, contexts 128/256/1024/4096, two warmups, ten timed repetitions, 32 teacher-forced decode tokens. Architectures are interleaved on one host within seed/context/repetition blocks. Input token hashes prove matching. The unchanged model API projects all vocabulary logits at all positions. Full prefill and chunk256 prefill are reported separately. We do not claim production-optimized generation speed.

Before timing, checkpoint, training metrics, source, corpus and tokenizer hashes must match the original receipts. Each trained checkpoint must pass full/chunked/single-token equivalence over 273 held-out tokens at absolute tolerance 2e-4, causal-prefix invariance, finite outputs and exact serialized-state continuation. At every timed context we also check full/chunked final logits. Failures remain visible and disqualify equivalent-inference claims; the tolerance is not widened to rescue an arm.

We measure logical state bytes and deduplicated backing allocations. The unchanged model can return slices retaining unused backing storage. Fresh-process lifetime peak RSS includes interpreter, checkpoint/model loading, inference and persistence, and is not model-only memory. The state file timing is after one decode token, includes write+fsync and cached load, and excludes device restart and loading weights. Energy is unmeasured.

## Run

Use Python 3.12, `torch==2.10.0` CPU and `numpy==2.3.5`. Download all `nano-*` artifacts from the original run into `artifacts/<artifact-name>/`, preserving their contents. No corpus regeneration or retraining is needed.

```bash
python -m unittest discover -s research/cog-efficiency-001 -p 'test_checks.py' -v
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python research/cog-efficiency-001/benchmark.py --artifacts artifacts --data artifacts/nano-shared-corpus --out efficiency-results
python research/cog-efficiency-001/memory_postexec.py --artifacts artifacts --data artifacts/nano-shared-corpus --results efficiency-results
python research/cog-efficiency-001/aggregate.py efficiency-results
```

The output directory must be new. Failures preserve raw evidence. `aggregate.py` rejects incomplete, duplicate or unmatched cells. The full campaign has 840 timed rows, 26,880 measured decode steps and 84 fresh-process memory cases. The GitHub workflow verifies utilities on pushes to this branch and runs the full campaign only on manual dispatch.

## Process memory correction

See `AMENDMENT_A1.md`. The original `ru_maxrss` values inherited a pre-exec high-water mark and cannot compare architectures. A1 preserves every original measurement and repeats only the 84 memory cells using worker-local `/proc/self/status` VmHWM and VmRSS. Use the corrected `postexec_peak_rss_bytes` field. The aggregate verifies matching tensor-state counts and exact restoration in the supplement; the timing file is hash-checked unchanged.

## Interpretation

The original held-out NLL and train duration are joined to inference results; training duration remains observational across hosted runners. Small English TinyStories models do not qualify Nigerian language, reasoning, retrieval, production or long-context comprehension. Contexts above 256 are systems extrapolation. Empirical p95 is descriptive, not a confidence interval. No GPU or energy extrapolation is permitted. Choosing a model requires a workload and quality floor; this report deliberately does not collapse different objectives into one score.

For Woyengi, the next decision is whether a measured advantage survives a real task and deployment target. A faster training run, a smaller recurrent state, and faster decode can point to different choices.
