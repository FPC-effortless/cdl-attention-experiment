# COG-LM-SLOT-READ-001: recovery milestone, no model decision

The rolling GPU trainer recovered its native parent weights and optimizer/RNG state at step 640 after a runtime change. The replay then finished the 1,200-step parent and the 320-step native continuation before a second runtime change. The restart did not change the data, architecture, steps, or draw order. The rolling train code is [pinned here](https://github.com/FPC-effortless/cdl-attention-experiment/blob/492bcde6583ae7b5b04819ee06576a9c8fc33f18/research/cog-lm-slot-read-001/resume_run.py).

## Verified retained states

| Phase | Highest recovered optimizer step | Status |
|---|---:|---|
| Native parent rebuild | 1,200/1,200 | All 330 recovered tensors are bit-for-bit identical to the earlier native parent. |
| Unmodified native control continuation | 320/320 | Completed training; weights, optimizer, RNG and step trace independently reassembled and hash-checked. |
| Local-input routing control | 1/320 | Last recovered state; incomplete. |
| History-conditioned routing candidate | No verified fit | Incomplete. |

The native control and first local update share the same exact parent and deterministic training draw hash. No comparison against the history-conditioned candidate is available, and **no architecture change is qualified**. The reused LAMBADA and WikiText development panels are not official tests.

Both the checkpoint source code and the corpus pins needed to resume are public. Unpublished weights, optimizer state, and recovery exports are held separately. Resume the local control from its saved step; do not repeat the parent or native training. After all three inference-ready arms exist, align their same-development receipts and evaluate the pre-declared full-context, carry-vs-reset, and ordinary-language checks.
