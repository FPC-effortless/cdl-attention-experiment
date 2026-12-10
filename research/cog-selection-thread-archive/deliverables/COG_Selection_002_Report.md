# COG-SELECTION-002: selecting experiments economically without losing memory research

**10 December 2026 · Offline implementation and retrospective audit · No training launched**

## Decision

Use fixed ridge to prioritize experiments, and retain exact random and simple observed-prefix selection as baselines. Qualify a policy that preserves explicit memory-mechanism coverage before allowing it to stop adequately budgeted research. The present evidence does not qualify language-only ridge, successive halving or learning-curve extrapolation to eliminate COG architectures at 100M–2B.

The principal new result is an objective mismatch: **language-trained ridge improves language selection while worsening the retained eight-key and reset diagnostics relative to random selection.** A structural diversity rule reduces this damage but does not remove it. The historical source's cognitive columns trained a separate predictor for each cognitive objective; they did not reveal this consequence of selecting for language alone. [R1–R3]

The tested implementation passes **76 tests**, and **10 scientific output files reproduce byte for byte** in a fresh directory. The local offline analysis took approximately **1.191 wall seconds and 1.189 process-CPU seconds**, excluding development, source recovery, tests, plotting and packaging. No new model training, model-weight execution or measured training savings occurred. [R4]

## 1. Evidence admitted and its limits

The exact source is COG-SURROGATE-001 at commit `58161d3d9fdbfabe6c8a61a1e0e831fff8a80ce0`. Its report is internally dated 9 December; this extension was performed 10 December. Ten imported reference files were verified against Git blob hashes and SHA256, including the complete 328,080-byte Walsh receipt and the normalized SEARCH development records. Historical bytes are unchanged; this package adds new code and outputs. No incomplete-training endpoint was relabeled complete. [R1, R5]

| Cohort | Admitted information | Supported decision | Unsupported inference |
|---|---|---|---|
| SEARCH-002 | 12 primary configurations × 3 seeds; static features and six approved development outcomes | Static pre-run ranking; cross-objective shortlist audit; configuration/seed/temporal holdouts | Historical successive halving or curve forecasting across all configurations |
| Walsh equal-time | 5 arms × 3 seeds; 15/30/60-second observations; timing and resource receipts | Retrospective prefix selection, halving, fixed two-point extrapolation | Adequately trained capability, cognitive competence, reliable long-horizon stopping |
| Constructed stress cases | Four deliberately specified futures sharing early observations | Software behavior under late changes and objective mismatch | Frequency of real COG late improvement or actual savings |

These cohorts remain separate. SEARCH uses its internal development split and development worlds. Walsh uses its permitted validation endpoint under a different training protocol. Official TEST and reserved worlds are not read or used for selection. The incomplete 64-step panel and engineering-only slow/geometric arms are not given terminal outcomes. [R1, R6]

## 2. Reproducing ridge and exposing its memory tradeoff

The original rule is preserved: alpha-10 ridge, an unpenalized intercept, five static features and training-fold-only standardization. Each of the 220 possible three-configuration pools is held out while the other nine configurations provide seed-averaged training labels. No candidate outcome is in the selector-facing object. The new audit fits on language BPB, freezes the shortlist and then scores every admitted objective. [R2]

Regret is the gap between the best available selected candidate and the best candidate in that same pool. Lower is better. For a two-candidate shortlist, the candidate best on language may differ from the one best on a cognitive diagnostic; these are **coverage** results, not a claim about one jointly capable model.

| Frozen language selection | Retained configurations | Language regret, BPB | Eight-key long-context regret, fraction | Reset regret, fraction | BB retained when available |
|---|---:|---:|---:|---:|---:|
| Exact uniform random | 1 | 0.012174 | 0.061886 | 0.196072 | 44.72% expected |
| Ridge | 1 | **0.004091** | 0.097881 | 0.297242 | **3.05%: 5/164** |
| Exact uniform random | 2 | 0.003571 | **0.019105** | **0.073430** | 77.24% expected |
| Ridge | 2 | **0.000667** | 0.041483 | 0.134659 | 33.54%: 55/164 |
| Ridge with temporal diversity | 2 | 0.001175 | 0.033310 | 0.118253 | 62.80%: 103/164 |

Source: complete decision records in `results/static_results.json`; exact random enumerates all unordered shortlists. BB denotes two slow and two reflection pathways. Each temporal class appears in 164 pools. These are related mechanisms within COG, not independent architecture families. [R2]

Ridge's one-candidate language regret reduction is again **66.4%**. Its cognitive consequences move in the other direction. Keeping two choices and requiring a different temporal structure improves memory coverage relative to unrestricted ridge, at a small language-regret penalty. Random two still retains better cognitive options on average. Consequently, this audit does not identify diversity as a universally superior selector.

The final-model distinction matters. Diverse top two has eight-key coverage regret **0.033310**, but if the retained model is ultimately chosen only by language loss, eight-key regret becomes **0.087316**. Reserving a useful option is only one part of a multi-objective research decision. [R2]

### This does not prove a competent architecture was eliminated

All four-key paired, eight-key paired and revision outcomes are zero, for all primary configurations and seeds. **Zero of twelve configurations passes the inherited memory gate.** Eight-key long-context and reset are useful varying diagnostics, but they are not substitutes for the failed paired/revision requirements. We cannot identify which configuration would acquire the required competence after adequate training. [R1, R2]

Thus the demonstrated failure is objective mismatch and loss of structural coverage. Actual late emergence of COG memory competence remains unobserved in these data.

### Sensitivity beyond the original overlapping pools

A stricter retrospective split holds a seed out as well as candidate configurations: fit on the other two seeds in the other nine configurations, then adjudicate the held-out seed of the held-out configurations.

| Held seed | Ridge-one language regret | Random-one language regret |
|---|---:|---:|
| 9501 | 0.010266 | 0.023492 |
| 9511 | **0.006065** | **0.004022** |
| 9529 | 0.013873 | 0.020589 |

Ridge still loses to random on seed 9511. In the separate holdout of every BB configuration, ridge top two has **0.016560 BPB** regret against **0.010087** for random top two. Temporal diversity cannot help a candidate pool containing only BB. Three related temporal blocks cannot establish broad family transfer. No naive confidence interval or significance claim is calculated from 220 overlapping pools. [R2]

## 3. Comparing continuation policies on the supported timing panel

The timing replay considers the original five arms and three seeds. At every selection point, the policy receives only immutable observations available at that rung. Endpoint labels enter only after choices are fixed. Halving does not see later observations of already eliminated arms. Exact random outcomes enumerate all ten possible two-arm shortlists, rather than estimate random performance from a few draws. [R3, R4]

| Policy | Nominal training seconds per five-arm seed block | Recorded cumulative training seconds replayed, mean | Language regret, BPB | Nominal reduction vs all five |
|---|---:|---:|---:|---:|
| Complete all five | 300 | 300.380 | 0 | 0% |
| Random two before training | 120 | 120.152 | 0.705059 expected | 60% |
| Random two after all 15-second prefixes | 165 | 165.334 | 0.705059 expected | 45% |
| Best prefix candidate at 15 seconds | 120 | 120.301 | 0 | 60% |
| Best two at 15 seconds | 165 | 165.405 | 0 | 45% |
| Successive halving, 5 → 3 → 2 | 180 | 180.383 | 0 | 40% |
| Aggressive halving, 5 → 2 → 1 | 135 | 135.416 | 0 | 55% |
| Two-point curve extrapolation at 30 seconds; retain two | 210 | 210.357 | 0 | 30% |
| Diversity at 15 seconds; retain two | 165 | 165.405 | 0 | 45% |
| Diversity at 15 seconds; retain three | 210 | 210.389 | 0 | 30% |

Every cost in this comparison is a retrospective schedule calculation or replay of archived resource counters. **No policy in this table was prospectively executed. The percentages are not actual savings.** Completing all historical arms already incurred their costs. [R3]

The ordinary top-two prefix rule retains A0 Transformer plus Native COG on all three seeds. Halving and all three tested extrapolation shapes retain the same final pair. They buy more prefix observations without improving the recorded endpoint choice. Top one and aggressive halving discard Native COG. There is no cognitive endpoint in this panel with which to evaluate that decision.

The 60-second endpoint is extremely short and the arms have different sizes and throughput. It cannot determine relative eventual intelligence, data efficiency or long-horizon memory. Selection rungs based on equal wall time answer a practical resource question; they do not give slower implementations equal training exposure.

### What the literature contributes

Successive halving reallocates resources among remaining candidates. Hyperband varies early allocation aggressiveness across brackets. Their empirical benefits elsewhere do not certify COG stopping points. Learning-curve extrapolation forecasts a later outcome from early observations; probabilistic treatments make uncertainty central. [P1–P3]

Here there are only two trained observations before the terminal point. The implementation therefore uses fixed log-time, inverse-square-root-time and inverse-time two-parameter diagnostics. It refuses to fit from one trained point, and does not fit a flexible three-parameter curve or invent calibrated uncertainty.

Their retrospective forecast mean absolute errors are approximately **0.367395**, **0.172326** and **0.035990 BPB**, respectively. They select the same pair. Choosing the most accurate shape after inspecting these endpoint errors would be policy tuning on the evaluation panel; none is declared prospectively best. [R3]

Random-before-training is an essential comparator: it does not pay five prefixes for candidates it never starts. Random-after-prefix remains valuable as a matched-information-budget control. Confusing these two makes the economics of screening look more favorable than warranted. [R3, P4]

## 4. Premature elimination: supported observations and constructed counterexamples

The historical audit measures which cognitive options and mechanisms are lost; it cannot measure the rate of missing competent late-improving architectures. To test the software's failure modes, four synthetic futures share exactly identical 15/30-second observations: [R7]

1. A slow memory candidate later becomes the joint language-and-memory winner.
2. That same early-looking candidate never becomes competitive.
3. Language selection has zero language regret, while eliminating every candidate meeting the synthetic memory gate.
4. A reserved memory family's second-ranked member becomes the winner, so protecting only its prefix-leading member still misses it.

These cases show why early language curves alone cannot distinguish every future. Generic structural diversity can also fail when the number of families exceeds the available slots. Explicit reservation preserves a named mechanism, but not necessarily its best eventual member.

The synthetic gate, loss ≤1.8 and memory score ≥0.9, is an arbitrary test fixture. It does not modify the historical protocol. Scenario counts are not frequencies; no empirical false-elimination rate is reported. A protected third continuation costs additional nominal resource even when it produces no benefit. [R7]

## 5. Complete resource accounting

The implementation distinguishes cumulative training work, contained phase costs, local wall, separate reported durations and unknown complete costs. It includes every paid prefix, actual step overshoots, training targets, validation targets and warmup presentations. It does not add inclusive local wall to its own component times.

### Recorded full Walsh panel: fifteen fits

| Quantity | Recorded value |
|---|---:|
| Training-loop time | 901.140724 s |
| Setup | 6.119003 s |
| Warmup | 4.571616 s |
| Evaluation | 60.626819 s |
| Checkpoint creation | 1.589346 s |
| Logging | 13.722202 s |
| Unclassified residual within local wall | 8.772003 s |
| Inclusive local-fit wall | **996.541713 s** |
| Separately reported bootstrap | 21.522517 s |
| Separately reported same-session replay | 47.751936 s |
| Training target presentations | 486,866,944 |
| Warmup targets, restored and not scientific exposure | 983,040 |
| In-fit validation target presentations | 68,880,420 |
| Replay validation target presentations | 51,660,315 |
| Archived bundle bytes | 204,157,557 |
| Largest recorded training allocation | 2,546,392,576 bytes |

These values reconcile exactly in the ledger. The sum of local, bootstrap and replay durations is **1,065.816166 seconds**; it is not established as total elapsed campaign time or a provider invoice. A single recorded instantaneous power reading does not establish energy. [R8]

Still unknown: full historical SEARCH evidence acquisition, engineering qualification totals, earlier failures and retries, allocated idle time, complete billed GPU-hours, external persistence/export, independent external confirmation, executed training FLOPs, integrated energy and total dollar cost. The cost schema includes sixteen mandatory categories. Missing amounts stay null; it will not present a partial subtotal as a complete bill. Measured declarations require receipt references and scope, and are still distinguished from independent verification of those receipt contents. [R8, R9]

### Why a tighter timing replay still is not measured savings

The two-candidate 15-second schedule has 165 nominal training seconds per seed block, while the recorded cumulative training counters sum to **165.404521 seconds**. A conditional analogue of local execution lies between **179.958398 and 197.204851 seconds**, using exact full local cost for completed survivors, startup/warmup as a minimum for stopped candidates, and their recorded full-run overhead as a conditional maximum allocation.

That interval assumes the same uninterrupted trajectories, phase behavior and no extra stop/resume cost. It is **not a bound on future complete cost**. A real scheduler can add initialization, restoration, storage, idle periods and confirmation. The implementation leaves future complete cost and realized savings unknown. [R3]

For equal-cost candidates, prefix fraction f and k survivors from N candidates:

`training_fraction = f + (k/N)*(1-f)`.

With N=5 and f=.25, k=2 gives .55 of nominal full training; k=3 gives .70. If common overhead is c and additional policy overhead is h, both expressed in units of full training cost, the complete-cost reduction is:

`(1 - training_fraction - h)/(1 + c)`.

Common overhead cancels the absolute difference, not the percentage denominator. At c=.20 and h=.15, the two-survivor example yields **25% scenario reduction**, rather than 45%. This is algebra with chosen assumptions, not an estimate of the actual campaign. [R9]

## 6. Recommended strategy to qualify

Use a cheap, guarded allocation strategy: ridge or observed-prefix loss ranks promising candidates; explicit mechanism reservations and randomized rescues preserve information about memory research. Keep endpoints and protected evaluation independent from these decisions. There is insufficient evidence to select a universally best pruning rule today.

For pre-run ordering, retain alpha-10 ridge and exact random. For continuation, retain the simple observed-prefix rule as the main reference. Use ordinary halving, fixed-shape extrapolation and diversity variants as challengers. A more complex learned surrogate should have to improve joint quality at matched complete cost on fresh campaigns before replacing these inexpensive rules.

The prospective protocol has three substantive stages: [R10]

**Adequately budgeted shadow qualification.** Freeze policies and candidate blocks, then complete every candidate while recording sealed early decisions. This obtains the missing rejected-candidate outcomes and cannot save training cost itself. Establish training horizons from scale-specific exposure, optimizer schedules and meaningful learning-curve evidence. Complete at least the declared horizon for representative new memory mechanisms; do not treat a short completed screening budget as adequate training.

**Prospective live comparison.** After shadow qualification, run the actual interruption/resume policy in randomized independent campaign blocks, with random-before-training, full training and the strongest simple continuation comparator. Charge controls, rescues, failures, all prefixes, all continuation, validation and independent confirmation. Log selection probabilities for rescued candidates.

**Joint acceptance.** Proposed margins to freeze before new outcomes are 0.01 BPB language noninferiority and no more than 0.02 absolute degradation on each required cognitive outcome, plus each model's independent absolute competence gates. Preserve the inherited 0.90 paired/revision conditions for those exact tasks. Require positive complete-cost benefit with uncertainty at the independent-campaign level. These are proposed design choices, not newly established COG standards or altered historical gates.

Language quality, memory binding, revision, delayed retrieval, goal persistence, reset isolation, state size and latency remain visible separately. Saving time does not compensate for failure of a mandatory competence condition. If all candidates fail, report no qualified winner. Few correlated seeds or hundreds of overlapping pools cannot establish a low false-elimination risk.

## 7. Economical scaling from 100M to 2B

The current surrogate has seen roughly one-million-parameter related configurations. Moving to 100M–2B is a new domain. The economic sequence is to establish adequately budgeted 100M evidence, retain several distinctive mechanisms at an intermediate 300M or 500M scale, verify transfer at 1B, then choose a 2B investment from a measured quality/resource frontier. Scale transfer itself must be evaluated; a small-model winner is not assumed to remain best. [R10]

The table below is a **planning sensitivity**, using a dense reference `F≈6ND` and the chosen scenario `D=20N` subword tokens. It is not a COG scaling law, a training prescription or evidence that 20 tokens per parameter suffices. The literature supports analyzing parameter/data allocation jointly and cautions against treating an intermediate point on a long learning-rate schedule as an independently optimized short run. [P5]

| Parameters | Assumed tokens at 20N | Dense-reference FLOPs | Relative compute to 100M at same ratio |
|---|---:|---:|---:|
| 100M | 2B | 1.20 × 10^18 | 1× |
| 300M | 6B | 1.08 × 10^19 | 9× |
| 500M | 10B | 3.00 × 10^19 | 25× |
| 1B | 20B | 1.20 × 10^20 | 100× |
| 2B | 40B | 4.80 × 10^20 | 400× |

The files also include 50N and 100N sensitivity cases. At fixed tokens per parameter, moving 1B→2B multiplies this reference work by four; with a fixed data quantity, the same approximation gives only a factor of two. COG's executed work, state dimensions, precision, kernels, scan implementation, rematerialization and communication may differ substantially. Byte targets from the historical studies are not subword tokens.

Price an actual COG recipe from measured target throughput or executed FLOPs at its intended scale and hardware. For aggregate throughput q targets/s, g devices and hourly rate p per device:

`training_cost = D/q/3600 * g*p`, followed by complete nontraining costs.

No measured q, allocation invoice or validated large-model COG FLOP model is available here, so this study produces no dollar quote or large-model GPU-hour claim. Hypothetical throughput columns in the scenario file are explicitly labeled assumptions.

The selector can potentially reduce the cost of exploring unsuccessful branches. It cannot eliminate adequate training of the final winner. Qualification itself has a cost Q; if later comparable campaigns demonstrate expected net savings Δ>0, amortization requires approximately `ceil(Q/Δ)` campaigns. With unknown acquisition or complete operating cost, that payback remains unknown. [R9, R10]

## 8. Implementation and verification

The package contains distinct static selection, continuation, accounting and synthetic-stress modules; a command-line offline runner; full decision traces; compact CSV summaries; source manifests; and prospective documentation. It imports no model-training framework and has no remote training or scheduling integration.

The 76 executed tests cover original ridge reproduction, seed grouping, protected-role rejection, future-outcome poisoning, absent endpoint records, halving's information mask, exact random expectation, memory diversity limits, constant-zero qualification, prefix costs and overshoot, resource reconciliation, missing costs, billing provenance, scenario denominators and output custody. An independent internal review added ten adversarial tests and found issues in receipt provenance and overhead denominators; those issues were corrected before final validation. It is internal review, not external replication. [R4, R11]

All ten scientific output files reproduced byte for byte in a separate directory; nondeterministic local timing receipts are excluded from that comparison. Every imported source remained unchanged. The exact validation record and test output are delivered. No GPU training, protected-evaluation use, remote message, PR publication, merge or deployment was performed.

## Evidence and primary references

- **R1:** [Pinned COG-SURROGATE-001 report](https://github.com/FPC-effortless/cdl-attention-experiment/blob/58161d3d9fdbfabe6c8a61a1e0e831fff8a80ce0/research/cog-surrogate-001/REPORT.md).
- **R2:** [Static decisions and adjudication](results/static_results.json), [summary](results/static_summary.csv).
- **R3:** [Continuation decisions and resource replay](results/continuation_results.json), [summary](results/continuation_summary.csv).
- **R4:** [Executed validation](validation/validation.json), [test log](validation/test_output.txt), [local analysis receipt](results/execution_receipt.json).
- **R5:** [Source manifest](SOURCE_MANIFEST.json), [source verification](results/source_verification.json).
- **R6:** [Independent evidence audit](docs/EVIDENCE_AUDIT.md).
- **R7:** [Synthetic stress results](results/synthetic_stress_results.json).
- **R8:** [Historical resource ledger](results/historical_resource_ledger.json), [pinned raw timing receipt](https://github.com/FPC-effortless/cdl-attention-experiment/blob/479c4f5a46399a7bbc02505a9806755326b63b4c/research/cog-mirage-walsh-002/evidence/gpu_equal_time.json).
- **R9:** [Accounting and scaling scenarios](results/scaling_scenarios.json), [unknown-cost template](results/prospective_cost_template.json).
- **R10:** [Prospective qualification protocol](docs/PROSPECTIVE_PROTOCOL.md).
- **R11:** [Independent internal implementation review](docs/REVIEW.md).
- **P1:** Jamieson and Talwalkar, [Non-stochastic Best Arm Identification and Hyperparameter Optimization](https://proceedings.mlr.press/v51/jamieson16.html), 2016.
- **P2:** Li et al., [Hyperband](https://jmlr.org/papers/v18/16-558.html), 2018.
- **P3:** Domhan, Springenberg and Hutter, [Learning-curve extrapolation for hyperparameter optimization](https://ijcai.org/proceedings/2015/487), 2015.
- **P4:** Bergstra and Bengio, [Random Search for Hyper-Parameter Optimization](https://jmlr.org/papers/v13/bergstra12a.html), 2012.
- **P5:** Hoffmann et al., [Training Compute-Optimal Large Language Models](https://arxiv.org/html/2203.15556v1), 2022.
