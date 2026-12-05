# COG-NEXUS-DISTILL-001: can a training-only teacher improve relations?

**Decision: Keep true-label supervision as the default. This teacher recipe did not earn a change to COG.** The comparison tests a training signal,
not a new Nexus backbone, JEPA, actual text compression, or persistent
memory fidelity. See the [Nexus research order](NEXUS_V2.md).

## Design

Nine fits: three existing COG proposer checkpoints crossed with
true-label loss, true labels plus a MiniLM teacher, and true labels
plus deliberately mispaired MiniLM scores. The teacher saw exactly the
student's predicted COG spans, not its own entity proposals. I verified
the complete predicted span lists match across batching on all 614
training articles for all three seeds. The teacher processed training
articles only. The student dev split selected model and threshold;
the 100 official DWIE articles are the already-examined benchmark
from the [previous comparison](../cog-dwie-pretrained-001/REPORT.md).
They do not provide independent qualification for this new objective.

All three arms use 18,064 trainable residual parameters,
identical frozen backbones, identical pair sampling and a four-epoch
budget. True-label and teacher losses are written in [the protocol](PROTOCOL.md).
There are no teacher features, supplied spans or evidence locations in
deployment. The mispairing is a within-update one-row roll, preserving
the marginal targets but not fully removing correlations among nearby pairs.

## Results

| Objective | Triple F1 | Precision | Recall | Cross-sentence recall |
| --- | ---: | ---: | ---: | ---: |
| True labels only | 19.18 | 17.42% | 21.90% | 25.75% |
| True labels + teacher | 18.52 | 17.04% | 20.70% | 23.90% |
| True labels + mispaired teacher | 18.54 | 16.46% | 21.34% | 24.62% |

Teacher minus true labels: **-0.66 F1 points** (95%
paired document-bootstrap interval **-1.13 to -0.19**) and
**-1.84 cross-sentence recall points**
(interval **-2.68 to -1.07**). Intervals hold the
three seeds fixed. Teacher minus deliberately mispaired teacher:
**-0.02 F1 points** (interval **-0.42 to 0.39**).
The promotion gate was at least +1 cross-sentence recall point with
a positive interval lower bound and no more than 1 F1 point lost
versus true labels. It did not pass.

## Deployed cost

By construction, the inference graph and deployed parameter count are identical for all arms. In a single-thread, batch-one profile with
seed 107, p50 for the longest band (940–1679
tokens) was **9.43 ms** with true
labels and **9.12 ms** with teacher
training. Timings include input hashing, entity proposals, relation
scoring and output materialization, not teacher execution or evaluation.
These observations are not evidence of better matched-quality speed.

## What follows

Do not add the teacher to inference to repair this result. The next
architecture question is which relation information the compact
representation actually preserves, not simply whether it is diverse.
Test coding efficiency and decision fidelity separately; if a teacher
cannot make the evidence available to the frozen scorer, a narrowly
measured learned event read may be preferable to more context by default.
The [next protocol](NEXT.md) distinguishes that memory question from
actual text coding. Persistent writes remain unqualified.

[Replay instructions](REPLAY.md). The private handoff retains the nine
trained heads, per-article prediction IDs and logs without retaining
news text or teacher-state arrays.
