# COG-QUERY-SUPERVISION-021

Prepared 4 December 2026. Prospective synthetic query-decomposition study.
Status: implementation and verification; scientific results require actual CUDA fits.

## Question and predecessor

Can the recovered UNIFIED-020 COG memory learn two ordered reads from a single
tokenized compound query with 0%, 5%, or 100% training-only contributor labels?
Does its recurrent/gated path add benefit over a plain delta memory, GRU and
competent narrow attention under the same input and supervision conditions?

UNIFIED-020 already tested merged learned query vectors, direct addresses,
split banks and fully supervised contributors. Its next open question was
sparse/zero label dependence. This study adds a shared learned token-query
encoder and tests that dependence. It deliberately retains packed prefix
records. It is not a new COG-040 language model, unstructured prefix parser,
versioned memory study, or general attention-replacement qualification.

Original source: FPC-effortless/cdl-attention-experiment commit
`d59cba0d1f02f1606df81fe8b368403022aa6944`, UNIFIED-020 archive manifest.
Recovered full archive: 4,897,957 bytes; SHA-256
`61a85c202fd2b5a2644dbe6c0ccc91d6c2f3205c17652bf538854e541c07aadd`.
The three files in vendor/ are unchanged recovered source. The explicit COG
port is checked against historical forward computation before use.

## Frozen matrix and exposure

Four families (`cog`, `delta`, `gru`, `attention`) by three auxiliary-label
fractions (0, .05, 1) by three paired seeds (10007, 10009, 10037): **36 fits**.
Each has 2,700 updates, history batch 32, 86,400 fresh training histories,
691,200 packed-record presentations and exactly counted query-token exposure.
Total: 97,200 updates and 3,110,400 history presentations. Fixed step-900 and
terminal checkpoints are endpoints within one fit, not additional fits.

Every family has approximately 24,000 trainable parameters, including all
auxiliary heads. Useful feedforward widths match counts within 1%. The common
query encoder, record embeddings and output heads have identical initial
tensors for each seed across families; within-family initializations are
identical across label fractions. Data order is identical within seed across
every model and supervision condition.

Matching is by TOTAL trainable parameters, not inference-active parameters:
the GRU has 1,584 auxiliary-only support parameters which are absent from its
answering path. Their count and the inference-active count are reported for
every fit. A zero-label GRU does not learn from those heads. Support accuracy
is a mechanism diagnostic and is not a common architectural ranking metric.

The COG candidate retains the source paired recurrent gates, normalized delta
matrix, automatic query write, gated combination and residual readout. The
plain-delta comparator removes its recurrent/combination path, reallocating
parameters to the feedforward block. The GRU uses a fused implementation; its
support head is explicitly auxiliary. The attention reference uses two heads
and ten total projected dimensions, matching COG's 640-byte FP32 prefix state
at eight records. All controls include the current query in their state/read
operation. No arm receives a hard query-HOLD signal.

AdamW: learning rate .003, weight decay .01, default betas, gradient clipping
at norm 1; FP32, deterministic algorithms, TF32 disabled. This inherits the
predecessor optimization setting. Gradient norms and clipping frequency are
reported; they do not alone prove clipping caused a result.

## Inputs, labels and splits

Each prefix contains eight distinct keys from a sixteen-key vocabulary, with
eight possible values. Evaluation also uses sixteen records. Query tokens
contain both requested key names and explicit first/second language cues in
variable clause order. Prefix fields remain supplied; parsed query fields do
not. The tokenizer has 27 tokens, all represented in training, and pads to 64.
Twelve query layouts are used in training; four combinations of familiar
features are withheld. No unknown-token embedding is used to manufacture a
generalization failure.

The held-pair predicate is `(q0 + 3*q1) % 5 == 0`. TRAIN excludes that predicate
in BOTH orientations, so a held-query reversal cannot become a trained pair.
Train, development, near-test, pair-test, layout-test and joint-test use
separate random namespaces. Exact generator-oracle and exposure audits are
recorded before fitting.

Only `(prefix_keys, prefix_values, query_tokens)` enter any neural forward.
Contributor record positions enter the training loss only. Exactly one of
each twenty consecutive histories is label-eligible under a separate seed
hash. Thus the 5% condition gets exactly 4,320 labeled histories/8,640 indices
per fit. The same membership is used by every family. Zero and full masks are
nested. The auxiliary CE is averaged over labeled histories, coefficient .5;
an empty labeled batch contributes zero. This convention prevents a silent
twenty-fold auxiliary coefficient change. Effective updates/labels remain
reported because sparse gradients have different variance.

The total loss is ordered-value CE + aggregate CE + .5 contributor CE.
COG/delta/attention expose native address scores; the GRU auxiliary probe is
not represented as a native mechanism. The common primary measure is output
correctness. Aggregate success does not establish correct ordered reads.

## Evaluation and decisions

Every terminal fit is scored on 256 base families per panel at 8 and 16 records.
Panels: fresh familiar layouts/pairs, withheld ordered pairs, withheld layout
combinations, and jointly withheld pairs/layouts. Every family contains:

1. the base question;
2. reversed query roles;
3. a changed queried value;
4. a changed unrelated value;
5. permuted prefix order.

Queried values differ; each intervention is effective. **Primary:** both
ordered values must be exact in all five views. Report every seed, individual
answers, aggregate output, base-only answers and support diagnostics as well.
Bootstrap paired differences over seeds and base families, never dependent
views. Three-seed intervals are exploratory and not external replication.

The bounded near-distribution competence criterion is >=98% complete families
in EVERY seed. A failed reference competence check prevents architectural
superiority claims on that panel. Zero-label success is recorded as such;
sparse-label dependence is not claimed if zero labels already suffice.
Five-percent supervision is useful only if the gain over zero labels survives
the paired fresh panels, and any COG-specific gain must also survive the
same-supervision plain-delta, GRU and attention comparisons. Preserve failures
and quality/cost tradeoffs rather than combining incompatible metrics.

All 36 fits, source identities, matched tapes, initialization hashes, masks,
checkpoints and replay receipts must pass `analyze.py` before a complete-cycle
summary. A successful child exit or CI badge is not model qualification.

## Runtime, persistence and compute

Scientific fits require CUDA. Local CPU work is capped engineering checking,
clearly excluded from fit counts. One private Kaggle job uses two T4 child
workers, one 18-fit shard per device. Both devices first run source/streaming,
CPU-vs-CUDA forward/gradient checks and actual CUDA calibration (8 warmup + 24
timed optimizer updates per family). These are separately counted engineering
updates. No full shard starts unless both calibrated estimates fit the
remaining ceiling. Calibration also measures a full-sized evaluation, restored
replay, serialization and inference-profile cycle per family; the per-shard
estimate includes those measured costs, 30% reserve, 300 seconds additional allowance
and 180 seconds outer save reserve. No silent truncation or CPU fallback.

The prospective provider ceiling is 5,400 elapsed seconds, conservatively
10,800 allocated GPU-seconds (3 GPU-hours), with paid scaling disabled and live
free quota checked immediately before submission. Existing active jobs and
exact kernel identity are reconciled. This ceiling is not a promise of run
duration. An attempt identity and source manifest are saved before transfer;
uncertain requests are never resubmitted automatically.

Record training wall and update time; prefix processing, query/answer and
whole-request latency; batch 1/32; 8/16 records; logical and unique backing state
bytes; serialized bytes; save/restore latency and exact continuation logits.
These are compound-query measurements, not language-model token decode.
Weights-only checkpoint loading is mandatory. Partial jobs retain partial
receipts but cannot satisfy a full-matrix or promotion claim.

## Additional baseline scope

This is a controlled continuation of the source's compound-query mechanism.
It does not substitute a small delta reference for official Mamba or BDH, nor
claim a comparison against them. Those full-backbone comparisons remain in
their existing architecture-scale studies; no result here grants a broader
model or hardware promotion.
