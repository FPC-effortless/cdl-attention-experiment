# COG-LM-GROUNDED-001 — answer training did not qualify

**Decision: do not adopt the answer-only continuation.** All 360 CUDA updates completed on NVIDIA RTX PRO 6000 Blackwell, but the candidate returned zero exact answers with the supplied paragraph on the locked 192-question SQuAD 1.1 development slice. The baseline also returned zero. No separate head or reader and no change to native routing.

| Configuration | Exact / 192 | Token F1 |
|---|---:|---:|
| Existing native COG, supplied evidence | 0 | 0.95% |
| Trained native COG, supplied evidence | 0 | 0.81% |
| Trained native COG, question only | 0 | 0.51% |
| Trained native COG, unrelated evidence | 0 | 0.72% |

The predeclared gate was at least 48 exact answers and at least 39 more exact answers than **each** of the two candidate controls. It failed both requirements. This does not isolate a long-range memory problem; open answers fail even with nearby evidence. The unchanged baseline is not a matched attention model or an equal-update training control. One seed, short-passage development subset, no official test or deployment claim.

## Scope and replay

- Continued the exact native 17M COG language model (parent SHA-256 `cb56547b116ef3e0cb5500d7b2001716f55982d5c034d278ea8b37fc78a154ed`). The supervision changes only where next-byte loss is applied: target answer bytes, with the question and full source paragraph provided as context. Existing parameters and native autoregressive output are used throughout.
- Seed 9483, 360 updates × 8 examples, 10,091 eligible training questions. 192 questions selected by a fixed hash order from 1,054 eligible development questions. Article titles and exact paragraph bytes are disjoint across admitted official splits. No correct answer span, option, or evidence address was supplied at inference.
- [Pinned trainer](https://github.com/FPC-effortless/cdl-attention-experiment/blob/e225132f04e68630752c86b22955e20859fde19c/research/cog-lm-slot-read-001/grounded/grounded_train.py) · [Replay and verification](REPLAY.md).
- Final checkpoint SHA-256 `688b75cc3f11a518b90b5551e741cdfb1453ab58538d30b07350fc23a1c7c757`; raw receipt SHA-256 `67d83f81d4204bfee8e23f86f72b0ccb63fd4ea262dd3ca5232129a9f486844e`. Verified after export against per-question scores, optimizer step receipts, the pinned trainer, the fixed draw, and the locked development decision.
- The separate date-change panel is not a training input. No late-context test of this candidate was run because it did not qualify on nearby evidence. Do not infer the cause of the failure from this result alone.
