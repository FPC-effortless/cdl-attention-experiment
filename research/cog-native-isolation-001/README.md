# COG-NATIVE-ISOLATION-001

This is an additive fresh-process diagnostic for the original native T4
discrepancy. It reuses STRUCTURE-004 rather than replacing its existing evidence.
It never admits a full training campaign. No model or tolerance is modified.

The parent model, structure adapter, runtime and preflight Git blob identities
match original commit `5aa6f843b9bf296df78eb5eb9c24b4c755ce4680` exactly.
The later diagnostic utilities are pinned to
`ed417d59338e223e6b1c2c6a7a051743f7421bbd`; SHA-256 identities are enforced by
`SOURCE_LOCK.json` before each worker starts.

## What this adds

- One serialized model, AdamW state, parameter-name order, two real input batches,
  and CPU/CUDA RNG state shared by three separate CUDA processes and caches.
- A/B eager repeat and C whole-scalar-scan Inductor, without instrumentation,
  for exactly six initial optimizer steps at the original 17M/B4/T2048 scale.
- Unchanged legacy comparison ordering plus reference-relative comparisons,
  actual FP64-subtracted parameter changes, full-vocabulary mismatch records,
  document hashes, target offsets, and top-two margins. The sufficient prediction
  stability condition is **margin > 2 × maximum absolute logit perturbation**.
- Conditional fresh-process checkpoint/next-update comparisons for A and C.
- After a reproducible compiler failure: four first-step same-incoming-state
  AdamW replays, failing-parameter gradient/moment/FP64 update diagnostics,
  instrumentation controls and selection of the first differing scan call.
- Replay of that actual call using the existing independent serial and analytic
  references, followed by a post-update weight/path prediction cross-check.
- A 1,200-second total wall cap, process-group termination on timeout, preserved
  failure logs, hashes of completed files, no Torch install or CPU fallback.

Default execution preserves the original non-strict deterministic setting.
`--strict` is an explicitly labeled separate intervention, never a fallback.
Both require Tesla T4 and PyTorch 2.11.0+cu130; only CUDA device 0 is used.

```bash
python research/cog-native-isolation-001/isolate.py \
  --validation-jsonl /path/to/verified/dev.jsonl \
  --output /new/path/COG-NATIVE-ISOLATION-001 --wall-seconds 1200
```

Reconstruct the exact public fixture using the pinned STRUCTURE-004 README.
Use a new output directory for every run. Outputs include full uninstrumented
snapshots and optimizer checkpoints; do not discard these until custody is
verified. Trace snapshots can be large. The campaign performs no paid API calls.

## Interpretation and limits

Read `compare.json` before interpreting compiler errors. Eager nondeterminism
blocks downstream attribution. Every worker has its own PID and cache; compiled
execution cannot contaminate A or B. Initial inputs are loaded from the same
serialized file and its hash is reported by each arm.

The conditional trace currently localizes the first update. A failure confined
to update two is retained but requires a subsequent incoming-state capture.
The earliest differing scan boundary is **not** proof of the first incorrect
fused operation. Instrumented traces are admissible only when their exact
uninstrumented controls pass. A serial FP64 replay promotes captured FP32
operands; it is not a full-model FP64 reference.

The extra optimizer and restoration replays are conditional diagnostics, not
part of the six initial steps. Post-update prediction probes use the same
training-mode scan equations under `no_grad`; this changes autograd capture and
is explicitly distinct from the original gradient-producing forward.

This addendum does not establish an Inductor fix, throughput preservation,
long-run stability, all-five-arm acceptance, or model quality. No setting is
automatically changed to manufacture parity. The original five-arm gate remains
required before any broader release decision.

## Evidence crosswalk

| Record | Evidence and relationship |
|---|---|
| STRUCTURE-003 | Original T4 five-arm failure; preserved, not withdrawn |
| STRUCTURE-004 / PR #176 | Recorded Blackwell deterministic AOT-eager numerical pass; 48,876 checks; not a T4 or Inductor speed qualification |
| NATIVE-ISOLATION-001 | Fresh-process extension targeting remaining T4 and checkpoint gaps; see run receipt for actual execution status |

The source tests exercise checksum rejection, output preservation, budget
validation and failure admission. They are engineering checks, not COG results.

```bash
python -m unittest discover -s research/cog-native-isolation-001 -p 'test_*.py' -v
```
