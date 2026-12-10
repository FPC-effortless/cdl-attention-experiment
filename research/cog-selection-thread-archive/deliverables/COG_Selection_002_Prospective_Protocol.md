# COG selection: prospective qualification and scaling protocol

Date: 10 December 2026 (Africa/Lagos). Status: proposed protocol; no training launched by this work. Policy qualification, model qualification and a cost-saving claim are separate decisions.

## Adopted operating decision — 10 December 2026

The current policy is **ridge for experiment priority and shadow evaluation only**. Ridge cannot cancel an arm, shorten its allocation or stop a fit. In the next adequately budgeted COG comparison, freeze the static ridge picks and a matched uniform-random control before candidate training, complete every declared arm and seed, and then check whether the locked shortlist would exclude any configuration meeting both the campaign's predeclared language and memory requirements.

Reserve the full all-arm training budget plus complete overhead. The historical 45% continuation estimate earns **zero budget credit**. Even a successful shadow comparison does not measure realized savings; budget credit and automatic pruning remain disabled unless a later, separately justified live comparison establishes actual complete-cost benefit and the policy is revised.

A campaign with no jointly qualifying configurations is uninformative for competent-model elimination. Missing endpoints make the assessment incomplete. Do not count either case as evidence of safe elimination. Actual campaign language/memory thresholds must be bound before outcomes; proposed margins later in this document are not automatically adopted as qualification bars.

This adopted decision governs current work. The live-selection and reserved-continuation sections retained below are future research proposals, not active pruning authority. Campaign/source/data/budget/gate/selector bindings are still pending; no training launch or active campaign modification is implied. See decision COG-SHADOW-001 and its configuration template.

---

## 1. Decision supported today

Use fixed ridge and observed prefix loss as inexpensive reference policies, and investigate a protected allocation for distinctive memory mechanisms. Do not give any selector authority to permanently eliminate a memory architecture at scale yet. The pinned COG-SURROGATE-001 report is a retrospective development study: its 66.4% improvement concerns average language-selection regret, and its 45% figure is nominal continuation arithmetic. None of its twelve primary configurations meets the original paired-memory and revision requirements. The existing evidence cannot establish a selector's ability to retain an adequately trained, memory-competent winner. [S1]

This document proposes how to obtain that evidence. Numeric thresholds below are proposed engineering acceptance choices unless explicitly identified as historical requirements. They must be frozen before fresh outcomes are observed. They are not measured properties of COG.

## 2. Decisions and comparison policies

Two decision problems need separate analyses. Pre-run selection buys a small number of complete runs using configuration metadata and previously acquired training labels. Continuation selection first buys observations from every candidate and decides which trajectories to extend. A static surrogate trained on one campaign and a continuation rule evaluated on another are not a single head-to-head benchmark.

| Policy | Information available at decision | Cost that must be charged | Main failure mode to test |
|---|---|---|---|
| Fixed ridge | Static features; endpoints from permitted previous campaigns only | Label acquisition attributable to the selector; fitting; selected complete runs | Extrapolation to new mechanisms, scales or data; objective mismatch |
| Random before training | Candidate identities and declared eligibility | Selected complete runs; no mandatory prefix for rejected candidates | High outcome variance and missing rare useful families |
| Random after screening | Same paid prefixes as the continuation policies | Every prefix plus randomly selected continuations | Appropriate information-budget control, but more expensive than random before training |
| Prefix-loss selection | Current development loss at a frozen rung | Every prefix, scoring and selected continuations | Slow starters, throughput confounding and language-only bias |
| Successive halving | Development outcomes at increasing resource rungs | Incremental work at each rung, each rung evaluation and every resume | Irreversible elimination before a late improvement or memory capability appears |
| Learning-curve extrapolation | Prefix observations and frozen model assumptions | Prefixes, prediction fitting/calibration and continuations | Misspecified curve shapes; schedule changes; overconfident extrapolation |
| Diversity-preserving selection | Prefixes or static predictions plus predeclared mechanism groups | All ordinary costs and every additional reserved continuation | Spending on diversity without eventual competence; poorly chosen group labels |

Random search is a required baseline, with the sampling distribution and eligibility rules fixed. Successive halving is a resource-allocation method, while Hyperband explores multiple initial resource/allocation tradeoffs. Neither literature result establishes a reliable COG stopping horizon. Learning-curve extrapolation literature models uncertain future outcomes rather than treating a short observed rank as a guaranteed terminal rank. [S2–S5]

Report the cost-quality frontier as well as comparisons at matched complete cost. In particular, with five equal-cost candidates and two survivors, random selection before training costs two complete runs. It does not need to pay five prefixes. A matched-prefix random comparator is useful but must not replace that cheaper baseline.

## 3. Protected evaluation boundaries

Maintain three distinct accessible data roles and one sealed role:

1. **Model training:** approved training documents and development-world training examples; source and transformation hashes recorded.
2. **Selector development:** historical development outcomes admitted by the source protocol; new development labels used only in declared training folds.
3. **Prospective qualification development:** fresh configuration/campaign blocks excluded from selector fitting and policy tuning. Rung observations can be revealed only when their measured resource boundary has been reached. Their endpoints are available to an independent adjudicator only after decisions are frozen.
4. **Protected final evaluation:** official TEST, reserved worlds and other protected sources remain inaccessible to policy fitting, threshold choice, architecture search and rung decisions. Release/confirmation evaluation is performed once under its independent protocol. If final results motivate redesign, treat the redesign as a new candidate requiring fresh protected evidence.

Archive each source immutably. Derived manifests identify source commit, file hash, campaign, configuration, all seeds, data split, recipe, maximum horizon and admitted fields. The selector-facing object must contain no endpoint, final score, terminal rank, protected score or future timing field. The adjudicator must never write labels back into that object. Reject unknown split roles, incomplete records, NaNs, duplicated trial identities and inconsistent resource units.

Group all seeds and checkpoints of one configuration together. Validate separately with held-out configurations, held-out mechanism families, chronological campaign blocks and held-out scales. Keep feature scaling and hyperparameter selection inside training folds. A seed split alone does not measure architecture transfer. Overlapping candidate pools are not independent trials, and their count must not be used as an effective sample size. Original SEARCH-002 and Walsh panels retain their distinct evidence roles. [S1]

## 4. Adequate training is a prerequisite for decisive pruning

Define an adequately budgeted endpoint before comparing stopping rules. The endpoint is a declared research budget justified by the task, data exposure, learning-rate schedule and pilot convergence evidence; it need not be mathematical convergence to minimum possible loss. A short screening run is not promoted to an adequate endpoint merely because its declared run completed.

For each architecture and scale, record parameters, active parameters if different, representation/tokenization, unique training data, repeated exposures, target counts, cognitive-event exposure, context distribution, optimizer, batch schedule, learning-rate schedule and actual executed compute. Match the training data and exposure when comparing data efficiency. Separately compare quality at matched measured resource cost to answer the economic question. Slower implementations should not be declared scientifically inferior solely because an early wall-time rung gave them fewer examples; the practical throughput cost remains part of the economic analysis.

Use a schedule designed for the final horizon when studying continuation of that run. A prefix from a long schedule is not an independent short-horizon training experiment. If a policy changes the learning-rate schedule, restarts an optimizer or changes data after selection, that is a distinct intervention requiring its own measured outcomes. Chinchilla's analysis explicitly discusses how intermediate losses from a long schedule can bias conclusions about shorter training budgets. [S6]

Establish long-enough controls for the memory tasks: continue representative mechanisms through at least the predeclared full endpoint, with an optional extension defined in advance if the endpoint remains uninformative. If all candidate scores remain zero, the result is an uninformative competence comparison. It is not evidence that all mechanisms are equivalent or can safely be removed.

## 5. Memory-aware elimination and exploration

The concern is testable: a candidate can lose on early language BPB yet acquire useful binding, revision or long-horizon behavior later. Present evidence does not demonstrate such a late crossover for COG. A synthetic delayed-winner experiment tests whether a policy would miss one; it does not show that any real COG model will produce that trajectory.

Predeclare architectural strata using mechanisms: for example, temporal pathways, address/write rules, persistent-state structure and retrieval strategy. The exact inventory must come from the candidate specification. A generic COG-versus-attention quota is too coarse to protect diversity among COG variants. Mechanism diversity is an experimental allocation criterion, not a competence metric.

Use the following candidate policy for qualification:

- Reserve a continuation slot for a distinctive memory mechanism when ordinary language ranking would eliminate every candidate in that declared stratum. If there are more protected strata than slots, use an explicit rotation or recorded random draw across independent blocks; do not silently exclude the remaining strata.
- Preserve a no-early-elimination control from each newly introduced memory mechanism until an adequately budgeted endpoint exists. New mechanisms should be marked outside the calibrated selector domain.
- Add a randomly chosen rescue from otherwise rejected candidates in a predeclared fraction of blocks. Record its selection probability. This audit costs compute but provides information about missed late improvers. A survivor-only dataset cannot estimate the false-elimination rate of rejected models.
- Give uncalibrated or contradictory predictions an abstain/continue decision. If the allocation budget cannot cover all abstentions, report that the experiment is underdetermined and apply the frozen exploration rule. Do not reinterpret a budget cut as evidence of inferiority.

Assess distinct development outcomes without hiding them in a posthoc weighted score: language BPB; paired key/value correctness; revision and contradiction handling; delayed retrieval after distractors; persistent task/goal completion; reset isolation; save/restore continuation; persistent-state size and latency. Preserve historical four-key, eight-key and revision thresholds of 0.90 when those exact tasks and the inherited protocol apply. New real-data tasks need predeclared success thresholds and contamination controls. [S1]

For a memory-aware multi-objective rule, prune only when the candidate is confidently inferior on every required objective at the declared horizon, after its minimum evidence requirement. Until uncertainty is calibrated on held-out campaigns, call such bounds heuristic and do not use them for autonomous hard elimination. Constant targets cannot establish a predictive ranking. A development Pareto frontier can guide diversity without implying that every frontier point is useful.

Primary safety-of-selection outcomes are: retention of the best language candidate; retention of the best qualifying joint candidate; retention of each qualifying memory mechanism; joint quality regret; and false elimination of an adequately trained competent candidate. If no candidate qualifies, report the denominator as unavailable rather than a misleading 100% success rate.

## 6. Qualification stages

### Stage A: offline validation — this task

Reproduce admitted historical statistics, freeze a tested implementation, compare supported policies and exact random outcomes, and perform clearly labeled stress tests. Record measured local analysis CPU time separately from modeled training cost. Preserve missing costs as unknown. Do not launch training.

### Stage B: instrumented shadow qualification — future work only

Before future authorized training, freeze policy code, configurations, candidate pools, information masks, resource rungs, cost ledger, success metrics and acceptance rules. Train all candidates to adequately budgeted endpoints while each policy records the decisions it would have made at each rung. Decisions are sealed before endpoint reveal. This full-training shadow phase creates ground truth for missed candidates and makes no realized savings claim.

Include optimized attention and recurrent references where they address the scientific question, and enough COG mechanism variants to examine the intended generalization. Use at least three seeds as a development floor, while recognizing that three seeds cannot establish a rare-failure guarantee. Independent campaigns are the principal replication unit. Do not inflate the sample count using overlapping candidate subsets or repeated checkpoints.

Include at least four informative post-warmup checkpoints for serious curve extrapolation, span a meaningful fraction of the final budget, and calibrate predictive intervals on held-out campaigns. This is a proposed minimum design, not a theorem. Two prefix points fit a two-parameter trend exactly and provide no residual evidence for calibrated uncertainty. Check extrapolation across schedule phases and record ranking crossovers. Compare simple log-linear or fixed power-law fits before increasing model complexity.

### Stage C: live selection comparison — future work only

After shadow qualification, freeze one candidate policy and compare it against full training, random selection before training and the strongest simple continuation baseline using prospective randomized campaign blocks. Run the actual pause/resume, persistence, scheduling and verification paths. Retain a fixed rescue/audit allocation and obtain fresh confirmation seeds for selected candidates. Avoid changing the policy mid-block.

Report both the incremental operating cost of each arm and the total campaign cost, including controls and rescue trials. Parallel runs may shorten elapsed time while increasing accelerator-hours; report both. Shadow/qualification cost remains in the development ledger even if normal operation later becomes cheaper.

### Stage D: accept, revise or remain unqualified

A concrete proposed gate is: language noninferiority margin 0.01 BPB against the declared full-training selection baseline; each required cognitive success metric no worse by more than 0.02 absolute; every selected model meets its separate absolute competence requirements; and the lower uncertainty bound on complete-cost saving is positive. These are proposed margins for review before any fresh study, not universal scientific constants or modifications to historical promotion gates. A cost benefit cannot compensate for failure of a mandatory competence criterion.

Report uncertainty by independent campaign/family blocks, preserving within-block seed dependence. Predeclare a fixed analysis horizon or a valid sequential procedure; repeatedly inspecting ordinary confidence intervals until they pass is not a valid stopping rule. Report sensitivity to the worst seed and to held-out families/scales alongside averages.

For perspective, zero false eliminations among three independent qualifying opportunities does not show a reliable policy. Under an independent Bernoulli model, the exact one-sided 95% upper bound after zero misses in n opportunities is `1 - 0.05**(1/n)`. At n=3 it is approximately 63.2%; at n=59 it is below 5%. This is arithmetic illustrating the evidence burden, not a demand to run 59 copies of the same correlated experiment. With few expensive independent opportunities, report the wide interval and keep a protected exploration allocation.

## 7. Complete resource ledger and break-even accounting

For each attempt and stage, log actual begin/end times; allocated accelerator count/model; occupied accelerator-seconds; training active time; model forward/backward FLOPs using a documented convention; target count; validation compute/time; data/compile/setup work; checkpoint/restore/export time; CPU-hours; storage/egress; actual provider charges; failures and retries; and idle time while resources remain allocated. Energy is measured only with telemetry and a stated boundary. An assumed power draw is an estimate, not an energy measurement.

Avoid double counting. An inclusive local wall measurement must not be added to its contained training and evaluation seconds. Record the containment relationship. Distinguish local fit wall time, job elapsed time, billed occupancy and calendar duration. For mixed hardware, time totals alone do not represent cost or equivalent compute. Missing quantities remain `unknown`; they never become zero by default.

An offline interval that assigns a stopped candidate some or all of its archived non-training overhead is conditional on that allocation model. The observed overhead of a complete uninterrupted run is not an upper bound on a future policy that adds interruption, restoration, compilation, storage or scheduling work. Recoverable bootstrap and same-session replay receipts improve accounting coverage but do not establish total billed occupancy or complete campaign cost. Keep these boundaries explicit when reporting a historical timing counterfactual.

For candidate i, define `C_i(r)` as cumulative cost of reaching resource rung r under the unchanged recipe. The staged training component is:

`C_train = sum_over_stages sum_over_survivors [C_i(r_stage) - C_i(r_previous)]`.

Add policy-specific acquisition, setup, evaluation, interruption/resume, persistence, selector fitting, failed attempts and confirmation costs using non-overlapping categories. Use actual per-candidate timing at rung crossings, including overshoot. Linear interpolation between sparse timing records is a model assumption. It is not measured stop/resume behavior.

For the simple equal-cost scenario with N candidates, prefix fraction f and k complete survivors:

`C_nominal / C_full = f + (k/N)*(1-f)`.

With N=5, f=0.25 and k=2, the ratio is 0.55. With one extra complete exploration survivor (k=3), it is 0.70. These are nominal training-only ratios. With a 60-second horizon, the costs are 165 and 210 seconds versus 300 seconds. Random selection of two candidates before training costs 120 seconds before overhead. Do not report the 45% reduction as realized or use it as the random baseline's cost advantage. [S1 plus explicit arithmetic]

If `H_full` and `H_policy` are complete overheads, the operating benefit is `Δ = C_full_train + H_full - C_policy_train - H_policy`. The policy breaks even only when Δ is positive. At N=5, f=0.25, k=2, all extra policy overhead must stay below 2.25 complete-run equivalents to preserve a positive nominal benefit. That arithmetic does not show the inequality holds.

Let Q be the additional cost attributable to developing and qualifying the selector, and let Δ be a measured expected saving per comparable future campaign. The amortization threshold is `ceil(Q/Δ)` campaigns, provided Δ>0. Report both full research cost and marginal deployment cost. Previously incurred historical compute is sunk; replaying its records does not recover it. If acquisition cost is unknown, the amortization result is unknown even if selector fitting is cheap.

## 8. Economical scaling from 100M to 2B

Do not transfer a selector trained on roughly one-million-parameter, short historical runs directly to 100M–2B. Introduce scale as an explicit domain shift. Qualify the policy on adequately budgeted 100M experiments first; carry several distinct mechanisms to an intermediate scale such as 300M or 500M; validate transfer to 1B; and consider 2B only after the measured scaling frontier and complete budget justify it. A reserved memory candidate and an optimized reference should survive scale transitions while their value remains unmeasured. This is a proposed economic sequence, not evidence that a particular COG variant is best.

Chinchilla estimates a compute-optimal allocation for a specific dense Transformer/data/training setting, with model size and token count scaling together. Its reported 70B/1.4T example gives about 20 tokens per parameter. It does not establish a universal minimum or a COG optimum. [S6]

The following table gives planning scenarios only. The FLOP column uses the common dense-model approximation `F = 6*N*D`, with D=20N; it is not a measured COG FLOP count. Ratios of 50 and 100 illustrate sensitivity to longer training and are not convergence claims.

| Parameters N | Targets at 20N | Targets at 50N | Targets at 100N | Dense reference FLOPs at 20N | Relative to 100M at 20N |
|---|---:|---:|---:|---:|---:|
| 100M | 2B | 5B | 10B | 1.20e18 | 1× |
| 300M | 6B | 15B | 30B | 1.08e19 | 9× |
| 500M | 10B | 25B | 50B | 3.00e19 | 25× |
| 1B | 20B | 50B | 100B | 1.20e20 | 100× |
| 2B | 40B | 100B | 200B | 4.80e20 | 400× |

Under these assumptions, doubling N also doubles D, so reference training compute grows fourfold. The 2B scenario is four times the 1B scenario. This is why avoiding an unproductive full-scale branch could matter financially; it is also why an unvalidated early selector can be costly if it discards the useful branch.

Replace the reference model with COG measurements. The recurrent update, state dimensions, sequence length, scan/kernel implementation, rematerialization, optimizer, communication and active-parameter pattern can change both FLOPs and achieved throughput. A parameter count alone cannot price training. Track target counts in their true units: byte targets and subword tokens cannot be equated one-for-one. Fit any conversion from the same corpus and tokenizer, and report both representations and cognitive-event exposure.

With aggregate effective throughput R in executed FLOP/s and g allocated accelerators, a planning estimate is `training_wall_hours = F/(3600*R)` and `accelerator_hours = g*F/(3600*R)`. If actual target throughput q is more reliable, use `training_wall_hours = D/(3600*q)` for the exact recipe. Multiply accelerator-hours by the applicable quoted rate and add non-training billed costs. R and q must be measured at the proposed scale, precision, sequence length and batch regime or marked as assumptions; peak hardware specifications are not achieved throughput. No dollar price or COG GPU-hour estimate is established here.

A surrogate only reduces exploration cost if it can eliminate branches without losing the required quality. It does not remove the need to train the winning 1B or 2B model adequately, pay for data and evaluation, or recover capability after an architecture conversion. Separate the exploration ledger from the final-model training ledger. Distillation, recovery training and from-scratch pretraining have different histories and should receive separate cost models and selector validation.

## 9. Required prospective artifacts

Before future execution, freeze a candidate manifest; data/split manifests; mechanism inventory; adequately budgeted endpoint rationale; per-scale training recipes; policy parameters; random seeds and sampling distribution; rung/resource definitions; leakage checks; cost schema; objective/margin declaration; independent-block analysis plan; rescue allocation; stop conditions; and a signed/hash-addressed decision log format. After execution, retain all attempts, selections, rejected candidates, available endpoints, interval diagnostics, costs, missing-cost flags and confirmation outcomes.

Allowed current conclusion: the historical evidence supports testing cheap selectors and has motivated a guarded, measurable allocation strategy. Still unestablished: actual end-to-end savings, reliability for memory competence, generalization across architecture families, and economic performance at 100M–2B.

## Primary references

- **S1.** COG-SURROGATE-001 pinned report, source commit `58161d3d9fdbfabe6c8a61a1e0e831fff8a80ce0`: https://github.com/FPC-effortless/cdl-attention-experiment/blob/58161d3d9fdbfabe6c8a61a1e0e831fff8a80ce0/research/cog-surrogate-001/REPORT.md
- **S2.** Bergstra and Bengio, *Random Search for Hyper-Parameter Optimization*, JMLR 2012: https://jmlr.org/papers/v13/bergstra12a.html
- **S3.** Jamieson and Talwalkar, *Non-stochastic Best Arm Identification and Hyperparameter Optimization*, AISTATS 2016: https://proceedings.mlr.press/v51/jamieson16.html
- **S4.** Li et al., *Hyperband: A Novel Bandit-Based Approach to Hyperparameter Optimization*, JMLR 2018: https://jmlr.org/papers/v18/16-558.html
- **S5.** Domhan, Springenberg and Hutter, *Speeding Up Automatic Hyperparameter Optimization of Deep Neural Networks by Extrapolation of Learning Curves*, IJCAI 2015: https://ijcai.org/proceedings/2015/487
- **S6.** Hoffmann et al., *Training Compute-Optimal Large Language Models*, 2022: https://arxiv.org/abs/2203.15556 ; full text: https://arxiv.org/html/2203.15556v1

Literature motivates the comparison methods and identifies assumptions. Its reported speedups, scaling coefficients and empirical task outcomes are not transferred to COG.
