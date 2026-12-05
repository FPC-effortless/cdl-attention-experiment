# COG-SEMANTIC-001: directional semantic operations

**Decision:** use the factorized local encoder as the next baseline. All four
matched arms hit the accuracy ceiling. The result qualifies the single-event
synthetic diagnostic, not unrestricted semantic transfer and not the full
COG architecture.

Molab notebook (hosted copy in the private archive).
All 12 fits completed on NVIDIA RTX PRO 6000 Blackwell Server Edition,
PyTorch 2.11.0+cu130; shutdown verified. Seeds 107, 113, 127; 360 optimizer
updates, 24 five-view families per update. The same 384 held-out families in
each panel were scored by all seeds. Each fit got 384/384 strict families
on all four panels, including the held-out combination of inverse wording,
object-fronting and alternate verbs. All equivalence/reversal pairs passed
and the unrelated fields stayed unchanged. The held-out combination had
192 unknown-person no-write examples and 192 negated no-write examples per
seed; each fit passed all 384.

| Encoder / scoring | Parameters | B1 | B32 | B128 |
|---|---:|---:|---:|---:|
| Local, joint recipient and field | 8,135 | 0.516 | 0.543 | 0.533 |
| Local, factorized | 8,069 | 0.448 | 0.459 | 0.459 |
| Recurrent, factorized | 8,197 | 0.505 | 0.530 | 0.529 |
| Attention, factorized | 8,197 | 0.549 | 0.577 | 0.556 |

Milliseconds, median across three per-fit synchronized wall-time medians.
Includes encoder and overwrite on prepared device-resident tokens and
literal-match candidates; excludes tokenization, key discovery, host
transfers, checkpoint loading, and full-model inference. The local
factorized implementation took about 18% less batch-one latency than this
attention control; this is not evidence of beating a language model.

## What is and is not established

Equivalent positive sentences write the same object field and destination;
a reversal retains the word multiset but must change the destination.
Switching sale to loan changes the field to custody, not ownership. This
is an abstract snapshot update, not adjudication of seller ownership,
permission, or legal rules. The synthetic events are authoritative.
The memory backend is deterministic, identical in all arms, and writes
one field only. The positive final state is strongly supervised and its
difference from prior memory identifies the action uniquely. Exact
literal matching supplies candidate addresses, not semantic roles or the
gold write. A grammar parser checks generator correctness only.

The combination of seen forms was new, but all verbs, individual frames
and prepositions were seen in other combinations. The task uses short
structured sentences with one target object and only the two participants.
The saturated scores cannot tell whether models learned a reusable
operator or a reliable template shortcut. Next, use multi-clause inputs
where the closest person and object are distractors, and hold out full
constructions from training rather than another combination of familiar
cues. Keep attention, exact write semantics and paired reversals. Do not
increase model size or commit silicon based on this ceiling.

Raw notebook JSON SHA-256: `ce78cf6f51dbccbd423ed226b84f446a384bb6b4dc18ce2e61bb5e1cb239f2b8`.
Embedded source SHA-256: `d2c71251f11bf8f9d08ad72cd56e37339bd42091fc3df920c1e25ebaf8894176`.
This is a verified summary, not the complete raw JSON. No private data or
existing checkpoints were used and nothing was published to GitHub.
