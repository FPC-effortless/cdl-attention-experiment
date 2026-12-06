# COG-LM-SLOT-READ-001 — completed GPU comparison

**Decision: retain the unmodified native routing.** Earlier context in the first layer's slot-selection projection did not improve full-context or carried-state prediction relative to native COG on this run. History exceeded the parameter-matched local projection descriptively, but the paired interval included zero. Do not promote the patch.

## Measurements

Bits per byte; lower is better except for the descriptive reset-minus-carry gap.

| Routing | LAMBADA full | LAMBADA carry | LAMBADA reset | Reset minus carry | WikiText-103 |
| --- | ---: | ---: | ---: | ---: | ---: |
| native | 3.660202 | 3.660199 | 3.666387 | 0.006187 | 1.888164 |
| local | 3.660396 | 3.660387 | 3.666668 | 0.006282 | 1.888134 |
| history | 3.660253 | 3.660286 | 3.666589 | 0.006302 | 1.888189 |

History minus native full-context BPB: +0.000051, paired 95% document bootstrap interval [−0.000646, +0.000997]. History minus local: −0.000143 [−0.000526, +0.000229]. The slightly larger history reset-minus-carry gap vs native comes from a larger worsening of reset than of carry, not from better carried prediction. All paired differences for both controls on full, carry, reset, carry gain and WikiText include zero (20,000 resamples of passages/articles, not training seeds).

## Audit and scope

- One matched continuation per arm (same seed 9481), 320 updates × 4 × 1,024 next-byte targets per arm. The native parent matches the historical checkpoint SHA-256. All arms share the continuation draw `fec8d3af5f9cc6defbd057e17a1f788ea2b564a45b8228aefc01bcb04bed59b4` and the same panel.
- Evaluation: 256 fixed LAMBADA development endings and 60 WikiText-103 development articles. Official test, multi-seed replication, binding-specific qualification and throughput are out of scope. This was next-byte prediction by the native language model, not a separate fact reader.
- The foreground MoLab run restored parent 1,200, native 320 and local 1, then finished local and history and exited 0. Matched history and local arms add 3,072 trainable parameters without adding carried state.
- Reproduced aggregate scores from per-document receipts after export; checked all three inference weights against the receipt hashes, the per-arm traces, common parent/draw, IDs and target counts. Receipt archive SHA-256: `a5279ea21710f3630658b6a2c2a46ad54c83776126913af4e539935235cce9c4`. Unpublished weights and per-document evidence are kept out of this public branch.
- [Pinned runner](https://github.com/FPC-effortless/cdl-attention-experiment/blob/492bcde6583ae7b5b04819ee06576a9c8fc33f18/research/cog-lm-slot-read-001/resume_run.py) · [Prior recovery](https://github.com/FPC-effortless/cdl-attention-experiment/blob/51e2e9cad68b05544a32c6bc394c8b9e6450ca48/research/cog-lm-slot-read-001/RECOVERY.md).
