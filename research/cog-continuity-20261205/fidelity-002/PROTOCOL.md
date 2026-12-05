# COG-FIDELITY-002: ground an alias before making a bounded write

## Research dependencies

The [joint GitHub results index](https://github.com/FPC-effortless/cdl-attention-experiment/blob/85ff5e86b179dc1d0e228c0ee5e74d7eee0b63dd/research/nanocog-001/RESULTS_INDEX.md)
and [COG-ATTN-091–097b](https://github.com/FPC-effortless/cdl-attention-experiment/pull/78)
cover prior no-ID retrieval and memory diagnostics. Do not repeat
COG-FIDELITY-001 (hosted copy in the private archive):
its 16 literal exact-address slots passed, but its four-bank delta did not.
COG-BIND-OPEN-002 coupled sentence parsing, address inference, state updates,
and query/readout. COG-UNIT-004 coupled name grounding and multihop message
traffic. Here only write-address inference varies; the 16 slots, value
update, and full final-state scoring are identical. No new attention,
write algebra or relay is fitted. The held-out texts are synthetic.

## Inputs and counterfactuals

The starting store has 16 observed canonical spellings and scalar values.
They are new every history and are permuted before storage; there is no
fixed identity table or provided gold index. Two short raw announcement
records may contain “Tavar uses Toloq. Taven was seen nearby.” The leading
or trailing distractor names a *different* person whose record must not be
changed. The pending update supplies an observed spelling and replacement
value as two typed fields, intentionally bypassing update-sentence parsing.
The role and placement of words inside the announcement are not supplied.
The model may read both retained raw records. It is not a test of retrieving
a grounding from a long history, free-form natural language, or alias learning
without observable grounding evidence.

Every five-view family includes updates using either of the aliases, an
identical update with only the earlier alias assignment swapped, an
unrelated literal-person update, and an unsupported name that must result
in no write. When swapping alias assignments each announcement retains its
word multiset, because the two canonical spellings switch semantic roles
inside the packet. An order-insensitive reader that sees only those
multisets cannot solve both contradictory views. Each view's score checks
all 16 values, with zero tolerance for collateral overwrite. The replacement
is never an old value; changed output is not accidentally scored as intact.

## Candidate, controls, and limits

Two neural rank/comparison paths share character/word encoding and a local
convolutional role stack. Both get the same literal-match shortcut. The
control compares pooled vectors for alias-record roles. The candidate
preserves exact observed word strings through a bounded within-record join,
while learning token weights for alias and canonical roles. Exact string
matching is engineered, not learned; assigning lexical matches to identity
roles, instead of the nearby distractor, is the learned decision. The
role labels, parser results, and target slots are not exposed in training
or inference. Training uses final state likelihood for possible one-slot
actions. Because each edit has a unique visible result in this fixture,
this is a strong outcome supervision signal equivalent to identifying the
right action, not weak end-answer supervision.

Six GPU fits, three paired seeds, 480 matched updates x 24 five-view families.
All test names have initial characters absent from training names. Panels:
literal, novel aliases with familiar wording, near-identical spellings, and
held-out reversed wording. Run literal-only and erase-evidence diagnostics.
The grammar parser provides deterministic raw-text ceiling and audited
labels; it is not the proposed solution and never contributes to
qualification. Preregistered narrow gate: every seed must solve at least
90% strict families on familiar and near alias panels and block at least
99% unsupported names. Do not claim robust wording generalization unless
the reworded panel independently passes. Exact writes cannot protect the
right record after an incorrect choice of address.

## Measured scope

A 16-slot key/payload store with padded six-byte spelling keys plus two
packed announcement records uses 304 logical bytes per history. This is
neither device memory usage nor a hardware trace. Parameter totals are
10,387 in both arms, with 9,187 active in the token-matching arm and
10,387 in the pooled arm. GPU timing covers encoded input to routing and
overwrite, not tokenizer or I/O. The reference processes all 16 candidates
with fixed local evidence. Hardware should remain programmable until the
learned mechanism survives unseen wording and cost is measured.

Run `python ground.py` for the no-fit preflight. It checked 10,240 parser
views, exact no-write behavior, counterfactual word-multiset identity,
finite gradients, and exact same-input recovery from retained tensors.
`cog_fidelity_002_molab.py` is a self-contained CUDA notebook. It uses no
private data or existing checkpoints. GPU training has not run.
