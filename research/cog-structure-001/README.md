# COG-STRUCTURE-001: isolated native 17M recurrence integration

Prospective protocol: https://github.com/FPC-effortless/cdl-attention-experiment/issues/172

## Source and scope

Pinned repository parent `bfe7602deafa1726f807f2afd7b2d6ba190daac8`, branch `research/cog-lm-context-002-paired`; immutable TRI parent blob `5a0602df385663a169e853847c09a1fbe16cb914`. The adapter checks this blob before loading. This is the 12-layer all-H native 16,996,100-parameter core from that branch, not a claim that this is the newest source across all research workspaces. No trained checkpoint was loaded. Its published REPORT retains native as reference after the paired contextual-writer run; this implementation therefore holds the native writer fixed. It does not silently enable the contextual writer, Unified side branch, or legacy geometric communication bus.

The parent ties retention within each adjacent pair. The adapter replaces only its temporal scan, preserves innovation `(1-rho)*tanh(z)`, and leaves all address/payload/readout operations unchanged. Serial recurrence is `s[t] = rho[t] R(theta[t]) s[t-1] + innovation[t]`. Affine prefix composition uses real pair arithmetic and no division. Chunk size remains 64; chunks remain serial, as in the parent. This is not a globally fused GPU kernel.

## Explicit implementation refinement to protocol

Rather than a new dense angle projection, each pair reuses the contrast between its two existing pre-sigmoid gate features: `theta = pi*tanh(angle_gain*(gate0-gate1))`. Each learned gain starts at zero, preserving initial native output. This restricts the angle function relative to a full learned projection, a deliberate low-cost candidate whose semantic adequacy is untested. It adds 2,304 stored parameters (0.01356%). Existing paired gate projections remain active through their mean retention and learned angle contrast; no FF resizing is used at this engineering stage.

| Arm | Stored parameters | Trainable parameters | Temporal action |
|---|---:|---:|---|
| Native | 16,996,100 | 16,996,100 | Original paired diagonal |
| Zero | 16,998,404 | 16,996,100 | Rotation adapter, frozen zero gain |
| Rotation | 16,998,404 | 16,998,404 | Learned damped rotation |
| Anisotropic | 16,998,404 | 16,998,404 | Positive diagonal contraction |

Anisotropic control uses diagonal entries `rho**exp(+theta/pi)` and `rho**exp(-theta/pi)`, with identical native innovation and angle features. Entries stay in (0,1) for finite inputs, so this controls paired transformation capacity without rotation. All arms carry the same state shapes. The adapter clones its final temporal state to avoid retaining full prefix storage; native's returned temporal state can remain a view. Distinguish logical state bytes from backing-storage bytes; no memory improvement should be attributed to rotation itself.

## Executed validation

Five unittest cases passed locally on CPU, Python 3.12 / PyTorch 2.15.0+cpu (2.371 seconds):

- Full 17M native versus zero-angle logits and state parity.
- Both recurrence forms versus independent serial outputs and all input/state gradients in float64, crossing chunk boundaries.
- Native zero-angle scan parity and arbitrary streaming partitions with nonzero state.
- Model causality, serialized carried-state continuation, and nonzero finite angle gradients.
- Finite 16,384-step FP32 recurrence outputs.

These are engineering tests using generated inputs, not scientific training/evaluation. No trained semantic result, Transformer comparison, FLOP estimate, full-model long-horizon stability or GPU qualification is asserted. GitHub Actions repeats the tests on pinned PyTorch 2.6.0; its result must be read separately.

## Reproduction

```
python research/cog-structure-001/test_structure.py
python research/cog-structure-001/benchmark.py --device cpu --output cpu.json
python research/cog-structure-001/benchmark.py --device cuda --compile --output gpu.json
```

The benchmark uses untrained models with identical native initialization, batch one, fixed 128/1024-token inputs, two warmups and seven timed calls per measurement. Active gain is set to 0.1 for the systems screen. It records raw times, medians, logical and backing-state storage, counts, and CUDA peak allocation where available. Fixed arm order and a shared process limit inference from CPU timings. It measures neither scientific quality nor training throughput. CUDA/compile paths are supplied but not claimed executed.

## Next admission gate

First optimize/profile the GPU recurrence and backward path against native, preserving these correctness checks. Do not launch expensive semantic qualification on the assumption that unchanged state means unchanged latency. The registered 5% inference-overhead gate, adequate training budget, real WikiText/PAWS or QQP/MultiWOZ splits, matched GQA, three seeds, equal-data/time/measured-compute comparisons, checkpoints and complete metrics remain outstanding. Nexus Runtime remains the development priority.

## Observed CPU systems screen

PyTorch 2.15.0+cpu, two threads, untrained 17M models, batch one. Milliseconds, medians of seven calls:

| Arm | 128 B prefill | 1024 B prefill | Decode after 1024 B |
|---|---:|---:|---:|
| Native | 65.354 | 269.336 | 10.781 |
| Zero adapter | 80.636 | 509.442 | 13.871 |
| Rotation | 80.854 | 567.769 | 11.295 |
| Anisotropic | 71.384 | 330.939 | 12.913 |

Rotation 1024-byte prefill is 2.108x native and observed median decode 1.048x native. The CPU prefill measurement fails the provisional 5% overhead gate. Fixed-order, low-repetition timing is a bottleneck screen, not a precise architecture ranking; zero and rotation execute the same operator path despite differing observed timings. Do not infer that active rotation is faster than zero from this screen. Full GPU and training costs remain unknown.

All arms carry 58,400 logical bytes at batch one. Native retains 1,219,616 backing-storage bytes here, versus 58,400 for adapters, because the adapter clones final temporal state. This is a separate view-storage fix, not a geometric-memory advantage. Raw measurements are in `cpu_profile.json`. Stop advancement to scientific qualification until runtime is improved and measured on target hardware.
