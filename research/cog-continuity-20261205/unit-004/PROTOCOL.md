# COG-UNIT-004: ground local peer addresses in alias sentences

This experiment only extends the independent-unit branch. It does not change
COG-CORE, NanoCOG or Veritas. COG-UNIT-003 (hosted copy in the private archive)
reached 100% for tied rank-eight routing when the query was an exact bit tag,
and 98.1% on the perturbed-cue panel. Those scores do not establish that a
receiver can tell from language which peer the cue refers to.

## Dependency research

- The [GitHub results index](https://github.com/FPC-effortless/cdl-attention-experiment/blob/85ff5e86b179dc1d0e228c0ee5e74d7eee0b63dd/research/nanocog-001/RESULTS_INDEX.md)
  distinguishes PULSE's learned write selection and BIND-SYN's supervised
  addresses from downstream use of retrieved content.
- [LRR-001](https://github.com/FPC-effortless/cdl-attention-experiment/pull/36)
  already tests unseen lexical aliases in a supervised index with provided
  entity identity and fact boundaries. Here neither an entity ID nor an alias
  map is a learned-model input, and success requires three actual local hops.
- COG-BIND-OPEN and MANIFOLD already stress raw-text aliases and revision.
  This is not their rerun: it isolates peer selection and transport in a fixed
  graph. It does not test persistent storage allocation, correction, trust,
  arbitrary topology, or general language.

## Input and paired design

A receiver might read “Tavar uses Toloq. Taven is called Turix. Find Toloq.”
Its peers advertise “My name is Tavar.” and “I publish as Taven.” The
counterfactual switches the two canonical names in the declarations but leaves
the question, advertisements, payloads and cue token multiset unchanged.
Correct answers must switch. Separately, flipping the relevant or irrelevant
leaf's payload must, respectively, change or preserve the answer, and swapping
whole subtrees, including their observations, must preserve it. There are five
views per family. Exactly two neighbor ports exist per receiver; candidate
advertisements are visible via those ports, listed locally, not discovered by
the model. No entity identity is assigned to a token, and no field marks the
type of a word or its role. The tokenizer lowercases and retains only alphabetic
words and periods. Port and packet boundaries are supplied by design.

Train and held-out nonce names use disjoint initial-character pools but the same
alphabet elsewhere. Training varies name proximity, declaration order, and
literal versus alias queries. Four held-out panels separate literal lookup,
unseen aliases under seen templates, held-out reverse constructions, and
near-identical public names under those constructions. The reverse construction
is deliberately a stricter composition test, not a paraphrase claimed equivalent
by a natural corpus. Example: “Toloq is a name for Tavar.”

## Comparisons and gates

Planned: three paired seeds, two arms, six GPU fits. Both arms use the same
character/word local encoder and bounded recurrent relay, with cosine scoring
at rank eight. Only the final cue/advertisement projection is shared versus
separate (8,671 vs 8,927 parameters). Train dense using answer loss only; compare
dense versus hard traversal on each unchanged model. No explicit route labels or
route matching loss. The exact-grammar lookup reads the same raw texts and is
a deterministic synthetic control. Its routes also feed a diagnostic using
unchanged message transforms/readout, labeled separately. Plain literal lookup
abstains if an alias is not an advertised name. Root-cue removal and two-round
controls test causal dependence. A literal-control failure blocks claims about
alias grounding. Promotion requires at least 90% strict families and 95%
physical leaf routes in each seed on literal and seen-template alias panels.
The reworded and close-name panels must pass the same gates before making any
claim of robustness. No claim beyond the synthetic distribution is allowed.

## Hardware

Measure actual synchronized latency at batch 1/32/128 for raw-text end-to-end
and preencoded relay-only. Preencoded excludes token processing and comparison,
so never report it as end-to-end. Logical reference arrays include 7 x 22 x 8
uint8 cue characters, 15 x 7 x 8 uint8 advertisement characters (includes the
root's unused placeholder), 15 uint8-int8 payload fields and 960 bytes of FP32
neural state. The transient 14 match logits use 56 bytes in FP32. None includes
weights, encoder intermediates, allocator overhead or total device memory.
Keep the text encoder separate from the transport timing and use an optimized
software profile before any decision on chip instructions or memory layout.

`python qualify.py` runs the no-fit fixture and gradient checks.
`cog_unit_004_molab.py` is a self-contained CUDA-only runner. All inputs are
generated; no existing checkpoints, private datasets or external documents
are imported. There are no GPU results in this package.
