# COG-SEMANTIC-001: corresponding updates from different expressions

This synthetic pilot follows COG-FIDELITY-003 (hosted copy in the private archive).
The [nanoCOG index and PULSE lane](https://github.com/FPC-effortless/cdl-attention-experiment/pull/88)
already studied multi-hop custody, write accuracy, and reading routed values.
This is instead a single-event semantic test with the same exact-address
matcher and overwrite for all comparisons. No external files or existing
weights, no replay of prior experiments, and no changes to the COG mainline.

A narrow synthetic event changes one of two fields: owner or current holder.
For example, sale and purchase are equivalent descriptions of ownership
transfer; changing seller to buyer reverses the new owner. Loan changes only
custody. Events are treated as authoritative observations (this is not a
test of legal validity or whether a depicted seller previously owned an
object). Paired views share initial memory, people and object. Both target
participants differ from both previous values, so the old owner is not an
answer shortcut. Reversed semantics preserve the exact bag of words. A
negated event and an event involving an unsupported name alternate as no-write
checks. The held-out test combines inverse verbs, an object-fronted frame
and alternative wording; each appears in other combinations during training.
The other panels are in-distribution controls, not individually unseen
synonyms or syntax. Held-out names use disjoint prefixes.

Literal comparison against observed person and object names exposes only
candidate addresses, not semantic roles. All models receive the same
typed memory interface and tokenized text, not the ground-truth roles,
operations or parse at inference. A grammar control verifies the fixture
only. The loss uses final state and marginalizes consistent writes. Strong
final-state supervision uniquely identifies the changed field and recipient
in positive views. Invalid names are excluded from the candidate list, but
the model must learn to reject the event rather than write to its other
participant. Compare one matched local jointly scored model, stronger
factorization with the same local context, a recurrent factorized arm, and
a parameter-matched attention factorized control. The factorization is
between object, field, and recipient, not a complete representation of
subject, source and destination.

Three seeds per model, 360 steps with 24 five-view families each. Report
strict families, equivalence pairs, directional reversal pairs, each field's
counterfactual, and rejection versus unrelated-fact preservation. Advance
only if every seed clears 95% strict on the held-out combination, >=99%
on reversal and no-write checks, and competitive accuracy with attention
on the same fixtures. Any pass applies only to this generated grammar.
Benchmark encoder plus overwrite on already-addressed token tensors and
measure input matching separately in future work. Logical payload memory
is 16 bytes, plus up to 80 ASCII spelling bytes for the observed five-byte
keys and convention-dependent indexing overhead. No production timing claim.

CPU preflight verifies 10,240 labeled views, exact overwrite, the held-out
training cell, bag-preserving reversals, and finite gradients. The bundled
standalone notebook requires a GPU for training.
