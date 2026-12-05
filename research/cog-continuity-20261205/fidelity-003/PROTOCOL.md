# COG-FIDELITY-003: wording transfer and contradictory evidence

## What is new

COG-FIDELITY-002 (hosted copy in the private archive)
solved familiar wording even with nearly identical spellings, but changed both
word order and wording in its unsuccessful rephrased panel. This protocol
does not rerun those fits. It factors the two changes, keeps the same token
matcher and 16-slot overwrite, and adds corroboration and contradiction.
The [GitHub index](https://github.com/FPC-effortless/cdl-attention-experiment/blob/85ff5e86b179dc1d0e228c0ee5e74d7eee0b63dd/research/nanocog-001/RESULTS_INDEX.md)
and [LRR-003](https://github.com/FPC-effortless/cdl-attention-experiment/pull/38)
cover prior raw-token addresses. This lane isolates a single commit from
typed recipient and replacement fields plus two raw announcement packets,
not end-to-end reading, arbitrary paraphrases, source trust, or multihop
relational reasoning.

## Paired language factorial

- Forward: “tavar is known as toloq.”
- Reverse: “toloq is what tavar is known as.”
- Lexical variation uses “listed” rather than “known”; as a separate stress
  test, neither training arm sees “styled.”
- The narrow arm sees only forward-known. The diverse arm sees forward-known,
  forward-listed, and reverse-known in equal expectation. Reverse-listed is
  held out from both. This tests novel composition of seen components for the
  diverse arm; novel lexical items are measured separately.
- Each held-out panel uses the same people, assignments, positions, values,
  distractor and update, changing only the announcement construction.
  Training arms see identical names and observations outside the wording.
- A swap retains the same correction and the announcement word multisets
  but switches who owns the alias. All names are synthetic and the held-out
  initial characters are disjoint from the training names.

## Conflict policy

The existing matcher chooses contextual word roles and matches observed
strings, then supports a candidate slot. The normal router uses the highest
support and a null score. At inference only, compare it to a rule that vetoes
an alias edit when two relevant packets propose different records, or when
a relevant packet has an exact tie. “Relevant” here means the literal
recipient token is present in that packet. Direct literal targets keep
their existing priority. The guard receives no parser results or true
slot labels. It can miss disagreement if both packets are misread the same
way, and can reject a legitimate edit if the parser becomes inconsistent.
There are no simulated trust weights or time-based overrides.

Evaluate both orders of two conflicting, equally trusted claims (no write),
and both orders of two corroborating claims (correct write must occur).
Neither train arm receives those four views. Report unsafe commit rate on
conflict, correct admission on corroboration, unsupported-name refusal,
ordinary five-view strict score, and strict correctness on all nine views.
Always refusing must fail. The exact same-input parser establishes the
synthetic ceiling but does not help the model select a slot. The CPU
preflight checked 23,040 labeled views, 1,024 combinations of confident
packet votes and presence masks, explicit tied-vote veto, and numerical
equivalence to the parent router's logits before applying the guard.
This verifies policy conditional on extracted votes, not neural accuracy.

## Qualification and cost

Six planned GPU fits, three paired seeds, 480 optimizer updates, batch
24 five-view families. One matched architecture (10,387 allocated,
9,187 active parameters), same literal write and final-state supervision
as the parent. Each observed final state uniquely identifies the correct
action by construction; no separate slot labels are supplied to the model.
On the held-out reverse-listed cell require at least 90% ordinary strict
families in each seed, at least 99% of paired conflicts rejected, and at
least 90% of paired corroborations committed correctly without collaterals,
before considering the guarded writer qualified on this synthetic test.
Report novel-lexeme results separately. No evaluation thresholds tuned.
The same 304 logical bytes are carried for both policies; count actual
already-tokenized GPU request latency at batch 1/32/128, including the
veto. These do not measure device-peak memory or chip performance.

Run `python wording.py` for the no-fit preflight. The bundled molab notebook
requires CUDA to launch. Synthetic fixtures only, no pretrained or existing
weights. No new GPU fits or Lean theorem checks have yet been performed.
