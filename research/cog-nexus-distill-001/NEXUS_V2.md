# Nexus V2: retain what downstream decisions need

**One backbone, one explicit memory policy, an optional reasoning path.**
Use the ten sources to define tests and training signals, not to add
ten inference components. No causal usefulness is inferred from a
latent vector merely being diverse, a state being stable, or a
compressor attaining a low coding rate.

## Order of operations

| Priority | Research decision | Evidence needed before promotion |
| --- | --- | --- |
| Now | Strengthen the current relation scorer without changing entity detection or deployed compute | Frozen-proposal comparisons on real documents, then an untouched corpus for a new architectural claim |
| Next | Apply selective predictive compression to state | Actual byte-exact coding and a separate decision-fidelity test for reference, relation direction, corrections, and abstention |
| Alongside memory | Audit recurrence stability on trained state trajectories | Finite-horizon amplification and recovery, including precision changes and state-dependent interference |
| After fidelity | Learn semantic event boundaries and optional reasoning steps | Gains at equal complete-request latency, not merely fewer tokens or recurrent cycles |
| After reliable actions | Add learning from authorized real outcomes with Veritas | Correct updates, retention with unrelated changes, and read-only/canary qualification before writes |

## Separate the three claims

1. **Text compression:** With arithmetic coding, report the actual
   encoded length including headers, vocabulary/side tables and any
   initial state. If model weights must travel, show inclusive size
   and the break-even corpus size; if the decoder is genuinely shared,
   report that assumption and amortize transparently. Check
   byte-for-byte decoding and synchronization for adaptation.
2. **Decision-sufficient recurrent memory:** Tiny persistent state is
   valuable only if it preserves the right identity, direction,
   negation, chronology and legitimate changes. Score these
   outcomes directly at matched bytes and latency. Do not use
   byte-exact text reconstruction as a stand-in for semantic memory.
3. **Predictive representation:** Freeze the downstream evaluator
   and hold compute/data fixed. Compare a prediction-only loss,
   prediction with a variance/covariance control, and prediction
   with [SIGReg](https://arxiv.org/abs/2511.08544). Measure rank and
   covariance for diagnosing collapse, then require gains on real
   relation/revision tests. [I-JEPA](https://arxiv.org/abs/2301.08243)
   motivates prediction in representation space; its published image
   experiment does not establish relational binding in COG.

For coding, the theoretical gap between a predictive distribution and
the data distribution is the KL term in cross-entropy. Actual coded
length additionally depends on finite probability precision and
protocol overhead. For state dynamics, use the discrete-time model:
local eigenvalues do not by themselves bound products of changing
or nonnormal Jacobians. Measure singular-value amplification of
products along real input trajectories and challenge the state with
real corrections. Lean is suitable for proving precise finite update,
scheduling and noninterference rules under stated assumptions; those
proofs do not establish learned competence.

## Split training and deployment

- **Nexus:** keep the measured local entity proposer and the
  endpoint-only relation head. Separate recurrence from write
  admission. Keep identity-sensitive state protected; defer an
  event compressor, energy relaxation or gated second pass until
  an isolated study shows positive return for its real cost.
- **Veritas:** remains external. It may supply teacher signals and
  test actions against observed outcomes. No persistent updates
  from this extractor: low precision and incomplete recall make it
  unsuitable as a writer today.
- **W-SPU:** co-design around observed SRAM live sets, read/write
  traffic, candidate fanout, and batch-one latency. Do not freeze a
  mandatory sentence reader, a reasoning loop, or a whole architecture
  into silicon before the learned mechanism passes its quality gate.

The first study below tests a training-only signal. It does not test
JEPA, text compression, memory stability, persistent writes, or an
energy-based reasoning loop. Those remain separate hypotheses.

## Existing dependency to reuse

The GitHub index also points to [SENSE-TOK-001](https://github.com/FPC-effortless/TAC-OSM/issues/667),
which already distinguishes causal compression from query-conditioned
offline retrieval and records lossless checks on a constructed fixture.
Start by reviewing that code and its newer reports. Do not recreate
the same fixture or treat the earlier engineering checks as real-corpus
qualification. INFO-001 should add actual bytes, authentic held-out
text, and a separate real downstream decision-fidelity result.
