# Equal-time pilot: execution and recovery

This caller guide accompanies [the prospectively published protocol](EQUAL_COMPUTE_PROTOCOL.md).
The scientific runner and analyzer were published at commit
`be6a4f10661b746c613df68a64f57fcf26e5eeee`, after the protocol at
`9e62686601bd442a19d94c6306555ed87705472a` and before the new timed GPU fits.
The original model source remains `b5bd460557a90f577e7da2d42071e74a27303d14`.

## Reproduction

Use the recorded CUDA environment and the frozen default configuration. Read the
protocol before spending compute. With the repository sources present:

```bash
python research/cog-mirage-walsh-002/run_equal_compute.py \
  --root ./cog-equal-time-001-runs \
  --cache-dir ./cog-walsh002-data
```

The caller uses the same `EqualComputeConfig` and `run` implementation as the live
notebook, attempting the fifteen runs in the declared counterbalanced order.
It records failures, does not aggregate an incomplete panel and does not change
the 60-second horizon. It has no automatic cloud provisioning or detached worker.
The CLI itself is an additional reproduction utility; the observed GPU execution
used the notebook caller described below.

## Live notebook

The [COG Walsh 002 notebook](https://molab.marimo.io/notebooks/nb_Sp7mBGJvo5tVWuWsoMVwmN)
contains separate cells for the equal-time pilot. These do not continue or modify
the earlier 64-step checkpoints.

The bootstrap cell checks every frozen source byte, downloads and verifies the
published equal-time protocol, executes CUDA engineering admission and prepares
only the pinned train and validation streams. The pilot cell retrieves the exact
audited trainer and analyzer from the stated commit and verifies their hashes
before importing or invoking them. Each fresh fit uses the default FP32 training
configuration, including the 60-second schedule and 15/30/60-second observations.

Its `ec_cached_timed_fit(arm, seed, execution_identity)` function returns the result
dictionary and the actual checkpoint ZIP bytes. The explicit identity binds the
runner commit and hashes, core commit, protocol, corpus manifest and numerical
environment. The trainer additionally binds observed GPU/driver identity.
Completed cached fits are checked against their returned ZIPs. A cache hit is
identified by the saved training record; it is not new training exposure.

The visible loop runs serially in the notebook. Per-update traces are written to
the run files; stdout reports starts, fixed endpoints, successes and failures.
The provider's cache has size and lifetime limits. A displayed download control
alone is not proof that checkpoint bytes were exported and saved.

## Retained state

Each completed inner ZIP contains exactly nine files:

- `run.json`, `progress.json`, `final.json` and `metrics.jsonl`.
- `consumed_starts.npy`, containing the actual used training-window starts.
- `latest.pt`, containing terminal model, optimizer, CPU/CUDA RNG, sampler state,
  cumulative training clock, observations and recovery identities.
- `endpoint-15s.pt`, `endpoint-30s.pt` and `endpoint-60s.pt`, containing the actual
  boundary model states and observations for independent inference replay.

The three endpoint snapshots support inference. Only the terminal `latest.pt`
retains the optimizer/RNG recovery bundle in the final export. Do not claim that
every intermediate model snapshot is a complete optimizer restart bundle.

A planned pause at 15 or 30 seconds can resume through the trainer while its
corresponding latest state remains available. Uncommitted training beyond a
saved endpoint blocks automatic resume, so lost work is not silently refunded
into an equal-time result. Changing source, protocol, data, device or numerical
environment also blocks continuation.

## Evidence and cost scope

The GPU receipt preserves every fit and endpoint, actual order, environment,
training time, update/target counts, overshoot, source/data hashes and bundle
identities. The separate analyzer verifies common prefixes of the paired streams;
faster arms correctly have longer terminal prefixes.

Setup, disposable warmup, evaluation, logging, checkpointing and export are
reported separately from the synchronized training-loop timer. The budget is not
equal total notebook duration, provider allocation time, FLOPs or energy. The
independent replay stage loads the 45 boundary model snapshots into fresh models
and evaluates the unchanged complete validation stream. The downloaded-byte
verifier additionally checks archive identities, saved sample arrays and timing
traces on CPU. Those two forms of verification are reported separately.
