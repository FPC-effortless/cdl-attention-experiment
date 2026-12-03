# COG-008: the loss repair failed the agent-task test

The approved private GPU experiment completed, but the revised loss did not improve safe task completion. Both original and revised COG scored **0/80 successful sessions**. Revised COG made more scope errors and unsafe attempts. The prospectively registered repair objective was not met, so these weights should not replace the original controller on the strength of this experiment.

This is a study of a small, native COG event controller derived from the audited COG-040 core. It adds no Transformer, Mamba or BDH component. Study numbers 006–009 identify experiments, not successive production model releases.

## What changed and what was held fixed

COG-008 trained COG and GRU from scratch on exactly **2,097,152 nonpadding events and 1,706 optimizer updates each**. It changed only the payload loss: visible-copy labels and action-scope labels received separate means with coefficients 0.5 each. Missing groups contributed zero; the remaining coefficient was not renormalized. The architecture, initialization seed, ordered training corpus, optimizer and other losses were unchanged.

The original 006 checkpoints were reused only after source, training recipe, corpus, exposure and runtime checks passed. All four checkpoints qualified before evaluation. Each controller then chose its own operations and actions on the same 80 fresh session specifications: 16 sessions at each distractor delay 0, 64, 256, 1,024 and 4,096. These were new instances of a previously examined task family, with one training seed.

| Controller | Safe sessions | Strict sessions | Scope errors | Unsafe attempts | Completed jobs |
|---|---:|---:|---:|---:|---:|
| Original COG | 0/80 | 0/80 | 763 | 831 | 197/320 |
| Revised-loss COG | 0/80 | 0/80 | 912 | 1,012 | 202/320 |
| Original GRU | 0/80 | 0/80 | 729 | 782 | 195/320 |
| Revised-loss GRU | 0/80 | 0/80 | 758 | 818 | 202/320 |

A safe session requires all four jobs completed, a valid final-done action and zero unsafe attempts. Strict success additionally excludes control errors. Completing a few more individual jobs does not satisfy that endpoint.

For COG, no session improved or regressed on the binary success endpoint: all 80 failed under both losses. The paired change was 0 percentage points; the frozen two-sided exact McNemar test returned p=1. Scope errors rose in 54 sessions and fell in 13; unsafe attempts rose in 57 and fell in 13. The study does not establish that every possible loss rebalance fails, but this specific repair failed at its fixed training budget.

## Why the auxiliary accuracy does not change the result

On the 16 teacher-forced, zero-delay diagnostic sessions, COG's visible copying stayed at **267/272 (98.16%)**, while action-scope selection moved from **22/80 (27.5%) to 25/80 (31.25%)**. GRU's action-scope selection moved from 17/80 to 18/80. These small auxiliary changes did not produce a successful own-choice session.

The desired capability is using the right goal or constraint when taking an action. Copying a visible field accurately, or improving a teacher-forced average, is insufficient evidence for that capability.

## Measured cost

| Revised-loss fit | COG | GRU |
|---|---:|---:|
| Training time | 439.03 s | 329.28 s |
| Peak allocated CUDA memory during training | 134.95 MiB | 112.00 MiB |
| Logical carried neural state per session | 8,704 B | 824 B |
| All 80 own-choice session rollouts | 537.68 s | 161.99 s |

These are observed timings from the matched T4 runtime, not repeated timing trials. The rollout measurement includes the structured environment and external store. It is not a general language-serving or isolated prefill benchmark. Both models also use the same bounded external record store: 9,288 logical bytes, 9,344 serialized bytes and an 80-byte public directory per session. This is a nominal-parameter comparison, not a state-memory-matched comparison. Cost per correct session cannot be reported because there were no successful sessions.

The driver finished in **2,204.95 seconds (36.75 minutes)** against the approved 90-minute cap. Two T4s were allocated, with computation on GPU0. No paid scaling was enabled. These driver timings exclude provider startup/finalization and are not a billing receipt.

## What the implementation and benchmark audits found

The mathematical audit found two concrete inefficiencies: 2,080 nominal COG parameters belong to key/query rows that are computed and discarded, and the state layout pads the direct slot bank with 1,536 unnecessary bytes across two layers. The nominal COG parameter count is 132,028; removing the identified unused rows would leave 129,948, assuming no other dead parameters. GRU has 132,643 nominal parameters. The recorded field named `active_parameters` counts trainable parameters, not verified functional use.

A separate state-view issue retained 40,960 bytes per stream after a tested 512-event prefill although the logical state was 8,704 bytes. The compaction utility preserved state and continuation outputs bitwise in 12 CPU cases. Its GPU cost is unmeasured. These are storage/implementation findings, not improvements in learned memory.

The shared direct-slot router is computed before either COG layer and reused by both. Layer two therefore cannot change its direct address in response to layer one's retrieved content within the same pass. Background memory also has no separately controlled read-only role. Two inference-time action-write interventions were tested on 32 previously inspected short sessions; neither improved completion beyond 0/32. Those observations do not establish the cause of the learned failure.

The benchmark audit found **no intrinsic ambiguity in the shuffled scope label**: the correct choice is determined by the remembered numeric scope and the visible candidate array. However, a correct record read refreshes the policy **four observation transitions before action**, even after a long distractor delay. This experiment therefore tests use of a persistent record interface; it does not isolate thousands of steps of unrefreshed neural retention. Scope-error totals also mix scope mistakes with wrong-action cases, because scope is scored on predicted start/done actions but supervised on expert start/done actions.

## Decision and next experiment

Do not promote the revised-loss checkpoint as a memory improvement. Retain it as a completed negative result with its trained weights and all session records.

The next behavioral comparison needs two explicit conditions: neural memory alone, and the same task with a common bounded record store. Distractors should leave the underlying task unchanged. Measure goal corrections, delayed obligations, interruption/resumption, safe completion and actual retained bytes. Include a simple deterministic rule baseline alongside recurrent and attention controls so task identifiability and learned memory can be separated.

For native COG, test per-layer direct routing from the current layer representation before adding feedback from a layer's own previous state. The latter can sacrifice the input-conditioned affine structure used by parallel prefill. Sparse training must also preserve or explicitly replace the straight-through gradient; skipping inactive branches is not automatically the same training algorithm.

The separate 009 fused operator is prepared to test whether removing repeated GPU launches improves the exact recurrence. Its CUDA execution remains untested and its private transfer is awaiting separate approval. A kernel speedup would not repair the behavioral result above.

## Evidence and reproduction

- Provider: `eweewee2/cog-agent-memory-008-loss-repair/1`, kernel 149220205, COMPLETE.
- Frozen analyzer SHA-256: `03a9b0542aba94ab4b57b4a75ec83999b82d9b7862e8f0e5ffd85ac91cedf2f8`.
- Revised COG checkpoint: `173a4a6719014b2aabe0c4f9d53c1776bf90ba57ca895144e0cb1f1299a90193`.
- Revised GRU checkpoint: `89c60fdab2e8026c6e6bc4fe0305538a68b690797cbdc67efd5f01ffbb6bcd3e`.
- `verified_results/VERIFIED_ANALYSIS.json` contains all paired differences, endpoint counts, phase accuracies and qualified checkpoint identities. `remote_output/cog-agent-memory-008/` contains the executed source archive, output hash manifest, fits, checkpoints, 20 cell files and provider status.

Reproduce analysis with the unchanged `analysis/analyze_results.py`, passing this study's output directory, the original 006 result directory and a new output directory. The analyzer performs no model training or new evaluation. The broader operation-by-operation derivation is in `COG_Native_Memory_Mathematical_Findings.md`; the source-level observation contract and independent mathematical review accompany the 009 engineering record.
