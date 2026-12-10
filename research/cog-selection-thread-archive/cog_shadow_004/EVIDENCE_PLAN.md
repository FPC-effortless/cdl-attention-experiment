# Evidence support for the unified shadow-policy runner

**10 December 2026. Offline evidence/method review. No new model, GPU or protected evaluation executed.**

The unified runner can share software contracts across policies. The existing archives do **not** support a single empirical comparison of all requested policies on one adequately trained cohort. Keep the static SEARCH-002 analysis and timed Walsh continuation replay distinct, and mark unsupported policy/cohort combinations explicitly. Synthetic integration cases test behavior; they do not fill missing real observations.

## 1. Policy/cohort support matrix

| Policy or endpoint | SEARCH-002: 12 related COG configurations × 3 seeds | Walsh equal-time: 5 arms × 3 seeds |
|---|---|---|
| Static historical language ridge | Supported retrospective held-configuration evaluation on allowed static features and language labels | Unsupported transfer: no validated mapping from these different arms/recipe to the SEARCH factorial |
| Uniform random before training | Supported exact choice expectation over declared configuration pools | Supported exact unordered-subset expectation; a future single seeded draw is a separate committed control |
| Prefix-loss selection | Not supported across the complete candidate set: full cross-architecture prefix trajectories absent | Supported at the observed 15s or 30s preterminal cutoffs |
| Successive halving | Unsupported for complete candidate-set trajectories | Supported 5→3→2 at 15→30→60 nominal training seconds, with recorded cumulative costs |
| New four-prefix learning-curve rule | Unsupported trajectory inventory | Ineligible: only two trained preterminal observations, at 15s and 30s |
| Historical two-point curve heuristic | Unsupported for the static cohort | Already evaluated as a weak fixed-shape retrospective diagnostic; preserve its old outputs unchanged |
| Diversity-preserving static/prefix policy | Static temporal groups NN/SS/BB can support retrospective quota/coverage analysis | Declared structural groups support retrospective exploration, not demonstrated memory competence |
| Language endpoint regret | Available on admitted development endpoints | Available at the archived 60s endpoint; not evidence of adequate pretraining |
| Nonconstant memory-diagnostic regret | Available for eight-long and reset, with language decisions frozen first | Unavailable; no admitted cognitive endpoint inventory |
| False elimination of a jointly capable memory model | Unidentified: 0/12 pass all historical paired retrieval/revision requirements | Unidentified: necessary memory outcomes unavailable |

The primary SEARCH dataset is one factorial campaign, not twelve independent architecture families. It crosses temporal patterns NN/SS/BB with two bank and two address variants. The 220 held-out three-configuration pools overlap extensively. Do not use 220 as an independent experimental sample count or turn its variance into a conventional campaign-level confidence interval.

## 2. Authentic inputs and preserved historical outputs

The files in `historical_inputs/` are exact copies from the prior completed study. `SOURCE_MANIFEST.json` records the original source, role, SHA-256 and byte length for each. Two raw inputs are pinned to the user-requested commit:

- [SEARCH normalized development records](https://github.com/FPC-effortless/cdl-attention-experiment/blob/58161d3d9fdbfabe6c8a61a1e0e831fff8a80ce0/research/cog-surrogate-001/evidence/normalized.json), copied as `SEARCH002_normalized.json`.
- [Walsh archived timing receipt](https://github.com/FPC-effortless/cdl-attention-experiment/blob/58161d3d9fdbfabe6c8a61a1e0e831fff8a80ce0/research/cog-surrogate-001/sources/walsh002/gpu_equal_time.json), copied as `WALSH002_gpu_equal_time.json`.

The earlier static/continuation CSVs and historical component ledger are copied unchanged as reference outputs. They retain the prior exploratory two-point extrapolation results. A stricter prospective admission rule does not retroactively delete those results or relabel them as adequate qualification.

Every real replay should authenticate the raw bytes before projecting the selector-visible view. Exclude endpoints and future observation rows from that view. The caller may retain the complete archive for separate adjudication, but a decision function must receive only its legal inputs. Unknown memory outcomes remain unavailable, rather than becoming fabricated zero scores or successful retention flags.

## 3. Supported Walsh replay and exact comparison values

The archive contains native, Walsh, band, dense-small and transformer arms, each with seeds 17, 29 and 43. All five arms actually finished. The observations at nominal 15, 30 and 60 seconds record cumulative training seconds, optimizer steps and targets, including step-boundary overshoot. The 60-second language winner is transformer A0 on all three seeds.

The following are unchanged **mean per-seed counterfactual training-component quantities** from the prior analysis, not new execution or complete-cost savings:

| Historical rule | Nominal training seconds | Sum of recorded cumulative training seconds | Mean language regret, BPB |
|---|---:|---:|---:|
| Complete all five | 300 | 300.380241306 | 0 |
| Random two before training, exact expectation | 120 | 120.152096522 | 0.705059069 |
| Random two after all 15s prefixes, exact expectation | 165 | 165.334220155 | 0.705059069 |
| Best prefix two at 15s | 165 | 165.404520728 | 0 |
| Successive halving 5→3→2 | 180 | 180.383339813 | 0 |
| Best prefix two at 30s | 210 | 210.356868350 | 0 |

The three previous fixed two-point extrapolators at 30s used the same 210-second nominal schedule and selected the same two finalists. Their forecasts have different errors; no shape should be selected retrospectively as if it had been frozen before endpoints. The new four-prefix rule must abstain on this archive. Do not treat the initial untrained loss at time zero as a positive-time trained observation, interpolate extra checkpoints, or consume the 60-second endpoint to obtain enough points.

The previous `diverse15_2` heuristic took different groups when possible but could not guarantee every group. Its selected pair happened to equal the best-prefix pair. That result is not evidence that the quota prevented a missed memory-capable winner.

## 4. Explicit diversity hypotheses

The previous retrospective structural map has **four** groups:

| Arm | Declared structural stratum |
|---|---|
| native | native_recurrent |
| walsh | structured_recurrent |
| band | structured_recurrent |
| dense_small | dense_recurrent |
| transformer | attention |

A size-two shortlist cannot guarantee one member of all four groups. Such a manifest must report infeasibility; the implementation must not silently weaken the declared guarantee. Increasing the shortlist to four would change the resource tradeoff and must be charged accordingly.

A separate admissible exploratory rule can reserve **one native-recurrent slot**, then fill the remaining slot by prefix loss. This protects only that stated stratum. It does not guarantee retention of Walsh/band, dense-small, attention, every COG lineage, or any competent memory model. Its group specification is available from architecture metadata, but the new rule is being considered after archived outcomes were known, so the replay remains retrospective. A future quota must be frozen before new outcomes and justified by the intended scientific mechanism question.

For the static cohort, the corresponding grouping can use NN/SS/BB. The language-selected candidates must remain fixed when computing diagnostic regret; fitting a separate ridge to each memory target answers a different selection question.

## 5. Cost boundaries the new runner must preserve

The Walsh hardware was one active **NVIDIA RTX PRO 6000 Blackwell Server Edition**, FP32. It is distinct from the later T4 numerical qualification campaign. Do not mix their device, precision or timing claims.

All fifteen archived fits sum to 901.140723917 training-loop seconds and 996.541713326 local fit-wall seconds. The local wall boundary explicitly excludes external persistence callbacks and idle pauses. Bootstrap and same-session validation replay are separately reported. Summed fit durations are neither calendar makespan nor a provider allocation invoice.

Full-fit phase totals exist for setup, warmup, evaluation, checkpointing and logging, with an explicit unclassified residual. Per-prefix cumulative evaluation/checkpoint/logging times do not exist. Training fractions therefore cannot proportionally manufacture complete prefix costs. Phase durations contained in inclusive wall time must not be added again. A hypothetical stopped trajectory has additional pause/resume/export/scheduling costs that have not been measured.

The uniform pre-run random baseline does not pay prefixes for discarded candidates. The after-prefix random baseline does. The same principle applies to a static ridge hypothesis: it must not inherit screening costs it did not use, and historical label acquisition remains a separate research-development cost. Actual all-arm shadow cost is unchanged by hypothetical choices; every arm finished, and no actual savings were measured.

## 6. Qualification limits and prospective use

The 12 SEARCH configurations have zero paired retrieval/revision success on the required historical metrics. Retaining a diagnostic winner or a structural stratum is not retaining a demonstrated memory-capable model. Walsh has no corresponding cognitive endpoints at all. Neither archive identifies the true frequency of late-learning memory competence or an adequately trained false-elimination rate.

Use synthetic late-winner scenarios to test the state machine, chronology and cost ledger, including a case where diversity costs more and yields no benefit. Label every such result as constructed. No synthetic count can estimate COG's real late-learning probability or justify a population error bound. Three seeds from one short campaign also cannot establish rare-event safety.

The unified runner should therefore report both supported results and explicit ineligibility. A future adequately trained shadow campaign can supply a common cohort, four or more predeclared trained prefix points for the new extrapolator, frozen static feature mappings, memory requirements and full resource receipts. Until then, the five methods share a software interface, not a validated common empirical comparison.

## 7. Independent implementation checks

The evidence reviewer inspected the new pure policy engine and trajectory accounting without editing their implementations. Targeted probes confirmed that inputs are not mutated; future milestones and extra memory-endpoint fields are rejected; altered state choices do not reproduce; and later losses from hypothetically eliminated arms cannot change successive-halving decisions. Replaying the exact Walsh prefixes for seeds 17, 29 and 43 recovered Native plus Transformer for prefix selection, 5→3→2 halving and the explicitly exploratory Native-slot quota. The historical ridge and new four-prefix curve rule abstain on that panel. Requiring all four structural strata with two slots is explicitly infeasible.

A parent-identified accounting issue in the curve path was corrected: if curve fitting becomes numerically unidentifiable after four prefixes have been paid for, the emitted path now retains those four known prefix stages. It still has no final shortlist or complete hypothetical result. An independent numerical-degeneracy probe verified that the known work survives abstention. Pre-run ineligible rules retain an unavailable path rather than a fabricated successful zero-cost result.

This review found two additional concrete resource issues. A row labeled as reaching a 15-second nominal rung initially accepted zero recorded training seconds; known recorded time must now actually reach the declared nominal-time rung, and known target counts must reach a target-count rung. Also, mixed byte/subword cohorts initially suppressed aggregate training-target totals but still summed their warmup targets together. Warmup counts are now grouped by unit, with combined mixed-unit total and subtotal unavailable. Independent probes verified both corrections, including the corresponding target-rung case. Unknown counters continue to remain unknown rather than being invented to pass validation.

The corrected archived normalization still reproduces **901.1407239170157 training-loop seconds** over all fifteen completed fits. Same-session replay contributes a separately identified **51,660,315 evaluation targets**; bootstrap's evaluation-target count is not reported, so a complete combined evaluation count remains unavailable. These checks validate resource transcription and arithmetic, not new model behavior, a provider invoice or savings.

Reviewed implementation identities:

| File | SHA-256 |
|---|---|
| `policies.py` | `d4cf551bc3762e2a8dbbca895f2c938430289dad0ab936db0a19064660b170a3` |
| `trajectory_cost.py` | `44b277b04a5e637e5d2cb06e9ccc480cd9dd00f990a778ec4aa71d0080e8a7d9` |

No unresolved material temporal-boundary or resource-unit defect was identified in those reviewed versions. Complete expected inventories, honest upstream provenance, source-based feature/stratum mappings, future endpoint adequacy and external commitment remain separate requirements. These targeted checks overlap the implementing agents' regression suites and must not be added to their test counts as independent scientific evidence.
