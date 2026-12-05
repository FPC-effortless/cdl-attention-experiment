# COG-FIDELITY-003: wording transfer and conflicting evidence

**Decision:** preserve the exact token matcher and slot writer. Promote
diverse wording training and the consistency veto as controls for the next
experiment, not as qualified general-purpose language or memory safety.
Molab notebook (hosted copy in the private archive).
All six fits completed on NVIDIA RTX PRO 6000 Blackwell Server Edition,
torch 2.11.0+cu130; shutdown verified. Each fit used 480 updates with 24
five-view families per update. The two training arms share architecture,
examples outside the wording, total exposure, and three paired seeds.

## Strict families: 384 per seed in each cell

| Wording condition | Narrow, ordinary five views | Diverse, ordinary five views | Narrow + veto, all nine | Diverse + veto, all nine |
|---|---:|---:|---:|---:|
| Forward-known | 1152/1152 | 1151/1152 | 1152/1152 | 1151/1152 |
| Forward-listed | 489/1152 | 1152/1152 | 486/1152 | 1152/1152 |
| Reverse-known | 0/1152 | 1152/1152 | 0/1152 | 1152/1152 |
| Reverse-listed, unseen combination | 0/1152 | 1152/1152 | 0/1152 | 1152/1152 |
| Reverse-styled, unseen verb but same frame | 0/1152 | 1148/1152 | 0/1152 | 1148/1152 |

The three seeds each saw the same 384 held-out families. A lexical change
alone caused between 47 and 366 strict passes per narrow seed. Reversing
the order while **keeping the same main verb** caused zero strict families
in every narrow seed; this isolates the effect of the reverse construction
rather than an unfamiliar main verb. It does not isolate name position
from all syntactic-context tokens (the reverse frame adds “what”).
Diverse training saw forward-known, forward-listed, and reverse-known.
It did not see reverse-listed. All three diverse seeds returned 384/384
with the guard on that held-out combination. Even “styled” uses the same
reverse frame here; this is not evidence of broad paraphrase generalization.

## Refusal without suppressing valid edits

For diverse training on reverse-listed, the router alone completed
ordinary edits and both orders of corroborating evidence in every family.
It failed to refuse the equally trusted contradictory evidence in any
of the 1,152 seed-family evaluations. The same fitted weights with the
consistency veto refused both orders of every conflict and still accepted
both orders of corroboration in every family. The normal training batches
did not contain conflict or agreement variants. The guarded result is a
system result, not a learned conflict policy. For novel “styled” the
guarded conflict-pair count is 1152/1152; corroboration is 1151/1152.
The narrow model rejects the reverse panels by over-refusing: it leaves
contradictory edits alone but fails valid alias edits. That is not
qualified as a success. The veto is conditional on extracted evidence
and cannot catch two packets confidently misinterpreted the same way.

Input signatures are raw announcement characters in two known packet
boundaries, a typed recipient spelling and replacement value, and a
16-slot existing state. The candidate uses engineered full-token
matching and a learned local role encoder. It sees no true slot indices
at inference. All synthetic ground truth comes from the generator and
the independently cross-checked grammar ceiling. No actual ownership
or custody changes were tested.

## Hardware cost

Across diverse checkpoints, the per-fit median already-tokenized CUDA
wall times (across-seed median, milliseconds) were 0.378 / 0.400 / 0.390
without the veto and 0.494 / 0.519 / 0.509 with it at batch 1 / 32 / 128.
The veto added approximately 31% latency at batch one in this eager
implementation. Both use the same 304 carried bytes. Do not infer
effective hardware memory traffic, power, area, or optimized speed.

## Next design decision

Keep identity, semantic operation, and commit separate. The meaningful
next discriminator is a directional event. “A sold to B” and “B bought
from A” should produce the same state change; “B sold to A” must not.
Keep the matcher and write backend constant so errors can be attributed
to operation/role interpretation. Check the existing PULSE/LRC ownership
and custody fixtures before implementing this, and avoid another
template-only scaling pass. Include a capacity-matched attention
control and measure the semantic pass before optimizing its hardware.

Notebook JSON SHA-256: `ee3763006598ea67febf1b51912a63f55da864dfcc44e8f99784372c3ca54c54`.
Embedded wording.py SHA-256: `e5f483a4abbcf13064afd0162b63117713899e647461d57f73e7f717ffcbbd27`.
This document is a verified summary, not the complete raw JSON.
