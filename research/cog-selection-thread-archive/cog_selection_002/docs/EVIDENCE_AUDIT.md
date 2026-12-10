# Independent audit of the COG-SURROGATE-001 evidence

Audit date: 10 December 2026. Scope: read-only inspection of the pinned report, analysis implementation, normalized development records, continuation results and exact timing receipt. No training, model-weight execution, protected evaluation access or remote mutation was performed for this audit.

## Decision supported by the archive

The archive justifies carrying ridge regression and simple observed-prefix selection into prospective qualification. It does not qualify a stopping policy for adequately trained COG models, establish which architecture will eventually become memory competent, or demonstrate end-to-end savings. The static-selection campaign and timed-continuation campaign answer different questions and should remain separate.

The report at the requested commit labels itself 9 December 2026. Its status is reconstructed retrospective development analysis. Historical outcomes were already known before reconstruction; the present follow-up is also retrospective. Nothing in this audit makes either analysis preregistered.

## What the two headline numbers mean

### The 66.4% result

There are twelve related SEARCH-002 COG configurations, with three archived seeds per configuration. The configurations cross three temporal patterns, two bank designs and two addressing designs. This is one factorial campaign, not twelve independent architecture families.

The policy averages the three seeds within a configuration and evaluates all 220 ways to hold out a three-configuration candidate pool. Each fit uses the remaining nine configurations. A fixed ridge penalty of 10, an unpenalized intercept, and training-fold-only standardization predict an endpoint metric from five static features: allocated parameter count, slow-layer count, reflection-layer count, presence-bank flag and factor-address flag. IDs and seeds are not features. Held-out labels adjudicate an already-frozen choice.

On language BPB, mean ridge selection regret is 0.004091 versus 0.012174 for exact uniform-random selection. The reported reduction is a relative reduction in regret, with an absolute difference of approximately 0.008083 BPB in selected outcomes. It is not a 66.4% reduction in model loss, compute, cost, energy or required training data.

The 220 pools overlap extensively and cannot be treated as independent observations for a standard error or significance test. Only twelve related configurations provide architectural variation. The posthoc seed audit is also not transfer to new seeds: the selector was fitted to means containing those same archived seed identities on other configurations. Ridge loses to random on seed 9511. Generalization to a new model scale, training regime, architecture family, corpus or campaign remains unmeasured.

### The 45% calculation

The separate Walsh panel contains five arms and three seeds, with observed checkpoints at nominal 15, 30 and 60 training seconds. Retaining two candidates after all five receive 15 seconds has nominal training-only cost

`5 × 15 + 2 × (60 − 15) = 165 seconds`

per seed, compared with 300 seconds if all five complete. This is 45% fewer nominal training-loop seconds. All historical candidates actually completed. Therefore the historical experiment saved no training compute by using this rule.

Both retained candidates were transformer A0 and Native COG on every seed. The A0 arm was the 60-second language endpoint winner. Keeping A0 alone also retains the observed language winner on all three seeds. These observations support a weak, very short-horizon prefix-loss diagnostic; they provide no evidence that a single-survivor policy safely preserves memory capability at an adequate horizon.

## Admitted evidence and its boundaries

| Evidence | What is available | Supported use | Unsupported inference |
|---|---|---|---|
| SEARCH-002 primary | 12 configurations × 3 seeds, six approved terminal development labels | Static-feature prediction and language/memory tradeoff audits | A complete architecture-level learning-curve replay |
| SEARCH-002 reference | One GQA configuration × 3 seeds | Reference performance under its recorded protocol | Learning variation within the attention family |
| SEARCH-002 excluded controls | Four configurations × 3 seeds, mixed-oracle or fixed-world regimes | Auditable exclusion inventory | Pooling these labels with primary `random_full` training |
| Direct SEARCH-002 recovery | Three SS_native_native seed artifacts | Cross-checking aggregate provenance for those records | A fresh replay of all 51 trained checkpoints |
| Walsh equal-time panel | Five arms × 3 seeds, 15/30/60-second observations | Prefix, sequential halving and constrained two-point curve heuristics | Adequately trained endpoint or memory-competence claims |
| Walsh matched-exposure panel | 36 fits paused at 64/3,072 updates | Incomplete-run inventory | Terminal-outcome fitting or adjudication |
| Walsh engineering qualification | Numerical and continuation checks for additional slow/cross/geo arms | Engineering evidence under its recorded scope | Trained outcomes for those extra architectures |

SEARCH-002 language labels come from an internal document-contained partition of official WikiText-103 training data. Cognitive labels use development worlds. Held query syntax in these worlds is not reserved TEST. Walsh uses its own validation endpoint and recipe. Neither numerical outcomes nor training-resource estimates should be pooled across those regimes.

The declared SEARCH-002 screening budget was 1,024 updates, 12,582,912 real-byte targets plus 8,192 four-key and 8,192 eight-key examples per fit, at approximately 1.077 million parameters. Completing this budget is not proof of convergence or adequate training. Model-parameter/token heuristics cannot convert byte-level targets and cognitive examples into a universally sufficient COG training budget.

## Memory-focused premature elimination

### The direct historical warning is an objective tradeoff

The original report fits a different ridge predictor for each metric. Consequently its eight-key and reset regret columns are not the cognitive performance of the candidates selected for language. A follow-up must freeze a language-based choice first, then evaluate its consequences on all other approved development objectives.

The mean configuration outcomes illustrate the conflict:

| Configuration | Language BPB, lower is better | Eight-key long-context fraction | Reset fraction |
|---|---:|---:|---:|
| SS_native_native | 2.049466 | 0.076823 | 0.378906 |
| NN_native_native | 2.055340 | 0.177083 | 0.000000 |
| SS_presence_factor | 2.064437 | 0.251302 | 0.333333 |
| BB_native_factor | 2.065514 | 0.251302 | 0.333333 |
| BB_presence_native | 2.092916 | 0.177083 | 0.545573 |

The best language endpoint is not the best endpoint for either nonconstant cognitive diagnostic. Dropping a candidate solely because of its short-horizon language rank can remove a candidate that remains useful on a cognitive objective. This supports tracking cognitive-winner retention and development Pareto-front retention alongside language regret.

It does not establish a late-learning advantage for any of these architectures. SEARCH-002 does not provide complete cross-architecture prefix trajectories in this package. Walsh's five trained arms do not include trained outcomes for the extra slow/cross/geo qualification variants. The archive therefore cannot estimate the true rate at which memory-centric candidates bloom late and are wrongly stopped.

### None of the candidates is demonstrated memory competent

All primary configurations and seeds have exactly zero on four-key paired correctness, eight-key paired correctness and revision paired correctness. The original necessary conditions require each of those to reach at least 0.9 on every seed. Thus 0/12 primary configurations pass; including GQA gives 0/13. Zero regret on any of these constant targets is not successful selection.

Use terms such as “retaining a diagnostic winner,” “retaining a structural family,” or “preserving a candidate for adequate training.” Do not call these candidates verified memory-capable winners. Structural diversity is an insurance policy against uncertainty; its scientific value remains to be measured prospectively.

### Appropriate stress tests

Synthetic delayed-improvement or delayed-memory fixtures can test whether a policy mechanically protects a late-learning architecture and whether the ledger charges the resulting continuation correctly. They must be separately labeled constructed adversarial scenarios. They do not estimate prevalence of late learning, expected savings or superiority on COG. Report a counterexample where the diverse policy incurs cost without benefit as well as one where protection helps.

## Accounting: measured, reconstructed and unknown

The raw Walsh receipt records the following archived full-panel values:

| Category | Recorded seconds | Scope |
|---|---:|---|
| Training loop | 901.140723917 | All fifteen completed fits |
| Setup | 6.119003011 | Sum of per-fit phase fields |
| Warmup | 4.571616343 | Sum of per-fit phase fields; restored before scientific sampling |
| Evaluation | 60.626818633 | Per-fit aggregate, not split by checkpoint |
| Checkpoint creation | 1.589346179 | Per-fit aggregate |
| Logging | 13.722202011 | Per-fit aggregate |
| Local fit wall | 996.541713326 | Includes local calls through checkpoint creation; excludes external persistence callbacks and idle pauses |
| Bootstrap | 21.522516551 | Separate top-level receipt field |
| Fresh-model validation replay | 47.751936478 | Forty-five same-session replays; not external replication |

Training plus the five explicit phase sums totals 987.769710094 seconds, leaving 8.772003232 local-wall seconds not classified by those sums. This residual should remain visible. Do not add the local-wall total to its component phase totals. Before treating bootstrap or replay as disjoint additional campaign costs, retain their scope and audit the runner's clock boundaries.

Individual observations record actual cumulative training seconds, optimizer steps, target presentations and budget overshoot. Those are sufficient for a training-loop counterfactual that sums each candidate's observed stop horizon, including the actual crossing update. They do not record cumulative evaluation/checkpoint/logging seconds at each prefix. Prorating each full-fit phase by retained training fraction is an assumption, not an observed prefix cost.

The ledger should expose an unknown complete cost when required fields are absent. It can separately report a measured-component subtotal, a full-historical accounting total, nominal schedule arithmetic, and a scenario calculation with declared overhead assumptions. A counterfactual fit-wall bound can be conditional on nonnegative archived phase costs and no new continuation overhead, but it is not a bound on real future end-to-end savings.

The receipt also lists bundle byte counts, step counts, hardware identity, precision and peak training allocation. File bytes do not determine storage duration or egress cost. Hardware identity and elapsed seconds do not determine energy or billed cost. Qualification checks have some update and forward/backward timing samples but no complete qualification wall clock. External persistence, queueing, failed-attempt history, idle allocation, export, complete acquisition cost, tariff and energy measurements remain incomplete or absent.

Include evidence generation and confirmation costs when evaluating a selector prospectively. A cheap ridge fit can sit on an expensive archive. Report both marginal-use cost with an already-existing archive and acquisition-inclusive cost, with a declared amortization horizon. Do not silently make archive generation free in a claim about reducing total research expenditure.

## Supported implementation design

1. **Preserve two analyses.** Reproduce the static SEARCH ridge/random comparison on its admitted development labels. Separately replay continuation policies on Walsh prefixes.
2. **Freeze choices before adjudication.** Selectors receive feature views or prefix observations only. Endpoint, future checkpoints and protected metrics belong to a separate adjudicator. Unit tests should change future labels and prove prefix decisions do not change.
3. **Use exact random comparisons.** Enumerate unordered subsets for the five-arm panel rather than reporting a noisy random draw. For a multistage policy, preserve the same count and resource schedule when constructing its random counterpart.
4. **Distinguish finalist counts.** A top-two policy and a final-single-survivor halving policy solve different selection problems. Report their count, training cost and regret together. Ceil-halving 5→3→2 at 15→30→60 costs 180 nominal training seconds per seed; fixed top-two continuation at 15 costs 165. Neither schedule inherits the other's reduction percentage.
5. **Constrain extrapolation.** At a 30-second decision there are only two noninitial trained points before the endpoint. A fixed log-linear rule or fixed-exponent sensitivity rule can be evaluated as a weak baseline. A flexible three-parameter power curve is underidentified. The initial loss at time zero cannot be inserted into a log-time curve by silently inventing a positive time.
6. **Adjudicate separate objectives.** Report language regret, cognitive-winner retention, structural coverage and eventual qualification separately. Do not choose new scalarization weights after seeing the held-out labels.
7. **Keep unidentifiable outcomes unidentifiable.** Constant paired/revision labels cannot estimate a competent-winner false-elimination rate. Three archived seeds do not establish a reliable population error rate. Synthetic crossing fixtures answer a software question, not the scientific prevalence question.
8. **Fail closed at the boundary.** Verify exact source bytes and schema, feature/metric allowlists, complete groups and roles. New files and outputs must not overwrite the source archive. No new training or protected TEST access is needed for any of these offline calculations.

## Primary source links inspected

- [Pinned COG-SURROGATE-001 report](https://github.com/FPC-effortless/cdl-attention-experiment/blob/58161d3d9fdbfabe6c8a61a1e0e831fff8a80ce0/research/cog-surrogate-001/REPORT.md).
- [Pinned reconstruction protocol](https://github.com/FPC-effortless/cdl-attention-experiment/blob/58161d3d9fdbfabe6c8a61a1e0e831fff8a80ce0/research/cog-surrogate-001/PROTOCOL.md).
- [Selector implementation](https://github.com/FPC-effortless/cdl-attention-experiment/blob/58161d3d9fdbfabe6c8a61a1e0e831fff8a80ce0/research/cog-surrogate-001/selector.py).
- [Normalized development records](https://github.com/FPC-effortless/cdl-attention-experiment/blob/58161d3d9fdbfabe6c8a61a1e0e831fff8a80ce0/research/cog-surrogate-001/evidence/normalized.json).
- [Continuation implementation](https://github.com/FPC-effortless/cdl-attention-experiment/blob/58161d3d9fdbfabe6c8a61a1e0e831fff8a80ce0/research/cog-surrogate-001/continuation.py).
- [Continuation output and recorded phase totals](https://github.com/FPC-effortless/cdl-attention-experiment/blob/58161d3d9fdbfabe6c8a61a1e0e831fff8a80ce0/research/cog-surrogate-001/evidence/continuation_results.json).
- [Pinned raw Walsh receipt](https://github.com/FPC-effortless/cdl-attention-experiment/blob/58161d3d9fdbfabe6c8a61a1e0e831fff8a80ce0/research/cog-surrogate-001/sources/walsh002/gpu_equal_time.json), SHA256 `aad46aa9a1c6fba06e74f7b4e560c9b9e496a0def4fa44bab1263fed7c920699`.

This audit reviewed the archived data and code; it did not rerun the archive's 87-test validation suite or claim independent replication of trained model behavior.
