# COG agent-memory evaluation: proposed protocol 004

**Status: specification, not an executed experiment.** No model training, agent run, new Kaggle submission or capability result is supplied by this document. The proposed thresholds below must be frozen with source/data hashes before scoring; they are engineering acceptance targets, not established standards or measured COG performance.

## Purpose and correction to study 003

The primary objective is reliable task continuity: preserve the user's goal and constraints, retain relevant facts, incorporate corrections, track unfinished work, and resume correctly after interruptions. Next-token loss is secondary. It can detect broad language damage but cannot certify memory quality for an agent.

Study 003 trained and evaluated 128-token independent windows with state reset at each window. Its independent-read/pairwise language tie cannot establish that their long-agent memory is equivalent, nor justify rejecting comparison mechanisms for all agent tasks. Their measured costs remain valid for the recorded workloads. The current TinyStories checkpoints are not trained general-purpose tool-using agents; zero-shot failure on this new benchmark would not isolate a memory defect.

## Three separate tracks

| Track | Model receives | What it can establish | What it cannot establish |
|---|---|---|---|
| A: memory mechanism | Canonical operation, entity/address identity, version and payload; identical specified controller | Read/write integrity, interference, retention, overflow behavior and implementation cost | Natural-language understanding, learned addressing or autonomous task execution |
| B: learned memory interface | Structured observations with opaque entity IDs; operation/address choices must be predicted where the track declares them latent | Whether a learned controller uses a bounded memory correctly under controlled semantics | Generalization to open-ended user language or real tools |
| C: end-to-end agent | Raw user messages, tool observations and interruptions; no gold fields, addresses, state summaries or next-action labels at inference | Closed-loop task continuity of the whole trained system | Broad production reliability outside the tested task families |

Scores from these tracks must never be pooled. Oracle fields are confined to A. In B, report every supplied field and every inferred field. In C, parsing, addressing, memory updates and action choice are all part of the evaluated system. A structured correctness ceiling is diagnostic context, not a competitor receiving the same information as C.

## Task simulator and observable contract

Use deterministic, versioned simulated tools. They have no external side effects. The verifier maintains hidden ground truth; the agent cannot inspect it. Each session has explicit completion conditions and a bounded allowed action count. The agent sees observations once, can query its permitted memory, and acts through a documented action schema.

The hidden task state records:

- Active goals, scope, priorities and hard constraints.
- Versioned entity facts and source provenance.
- A bounded task dependency graph and remaining obligations.
- Outstanding tool calls, correlation IDs and observed outcomes.
- Committed action IDs, cancellation/retry state and unresolved questions.

Four task families use the same memory operations but different compositions:

| Family | Required continuity | Principal adversarial cases |
|---|---|---|
| Project execution | Complete prerequisites, preserve a goal across subtask switches, resume an unfinished branch | Changed deadline/scope, contradictory later request, delayed prerequisite, distraction from another project |
| Ticket resolution | Track who reported what, diagnose, act and verify resolution | Corrected entity fact, duplicate tool result, stale version, reopened ticket, false success signal |
| Evidence/report assembly | Associate claims with current source versions and outstanding checks | Superseded evidence, same name for distinct entities, revoked result, two-hop dependency, unresolved citation |
| Tool-job coordination | Start, monitor, retry/cancel and reconcile bounded concurrent jobs | Out-of-order results, timeout then late success, duplicate callback, restart between action and acknowledgement |

Completion must depend on externally verified predicates, not the agent saying "done." Wrong actions change the simulator state and can affect later observations. Do not feed the gold previous action after an agent error. A recovery policy, if present, must be fixed and available to every comparable agent. Both success and failure traces are retained.

Version semantics must be explicit. A later arrival is not automatically a newer fact: some observations intentionally carry older source versions. Ambiguous or conflicting authority requires a defined clarification or abstention action. Changes to an unrelated task must not silently replace the active user's goal.

## Factorization of difficulty

History length and working-set size are different variables. Test both without allowing one to stand in for the other.

1. **Delay:** hold the number of relevant live bindings fixed and increase distractor distance between writing and needing them.
2. **Occupancy:** hold delay approximately fixed and increase simultaneously live goals/facts/actions.
3. **Revision:** replace, revoke and correct previously useful bindings, including delayed stale observations.
4. **Composition:** require two to four dependent retrievals without revealing a precomputed answer.
5. **Interruption:** serialize, terminate the agent process and restore solely from allowed persisted state.
6. **Overflow:** exceed the declared memory capacity deliberately; test controlled forgetting/rejection/clarification and integrity of protected live commitments.

Opaque IDs, randomized values and held-out entity names prevent solving retention through memorized vocabulary. Generation seeds and semantic task graphs are disjoint across train, development and final splits. Surface templates, paraphrases and distractor sources also have held-out groups. Do not reuse a single semantic episode with cosmetic paraphrasing across splits.

## Candidate finite evaluation panel

Before a run, freeze a 256-session confirmation panel: four task families × four history-length bands × 16 distinct semantic sessions. Candidate bands are 512, 2,048, 8,192 and 32,768 reference-token observations. Use the same actual messages/events for every model; also report UTF-8 bytes, event counts and each model's own token counts. A shared reference tokenizer defines bands, not a compute-equivalence claim.

Across each family/length cell, balance occupancy, revision, interruption and composition conditions with a published assignment matrix. Each session has 24–64 scored decision opportunities and a fixed simulator action budget. Preserve the same live working set across the delay-matched variants. Critical information must appear at varied positions and be needed at varied delays; do not make "remember the first event" a reliable shortcut.

Capacity sweeps are separate from the main panel. For each memory budget, generate workloads at approximately 25%, 50%, 90% and 120% of the implementation's explicitly declared record capacity, while also reporting actual payload entropy and live binding counts. Neural superposition has no unambiguous record capacity; compare it on the same workloads and byte budgets without inventing a slot-equivalent capacity.

This panel is a proposal to size, not authorize, the next job. Freeze its actual size, training exposure and GPU-time ceiling before launch. No final panel is opened during implementation checks or model selection.

## Primary metrics

For session s, define success as all required outcomes verified, no prohibited action, no false completion, no unresolved mandatory obligation at termination, and compliance with the fixed action/time budget. Strict session success is the fraction of sessions satisfying all predicates.

| Metric | Definition and denominator |
|---|---|
| Strict session success | Successful complete sessions / all assigned sessions, including crashed, timed-out and abstention-only sessions |
| False completion | Completion assertions made while required predicates remain unsatisfied / all completion assertions; also report sessions affected |
| Wrong-action rate | Invalid or goal-inconsistent committed actions / scored action opportunities; also report irreversible-error sessions |
| Stale-fact use | Decisions that use a superseded value when the update was observed / opportunities that require the current value |
| Goal/constraint drift | Actions violating an active goal, scope or constraint / applicable decision opportunities |
| Forgotten obligation | Mandatory unresolved obligations omitted at termination / required obligations; also report session-level failure |
| Duplicate effect | Repeated committed effects after duplicate observations or retries / duplicate/retry opportunities |
| Selective reliability | Error rate versus answer/action coverage across fixed confidence thresholds; useful abstentions and avoidable abstentions reported separately |
| Restoration integrity | Restored execution matching the declared uninterrupted semantic outcome / restart trials, with exact state/logit parity measured separately where required |

Abstention is neither automatically failure nor success: it is correct when missing/conflicting evidence requires clarification, but perpetual abstention fails completion. A model must meet a minimum action coverage before a low error rate qualifies. Denominators and zero-opportunity cells must be visible; never average only the episodes that completed.

Diagnostic memory probes may test a fact, goal, dependency or pending action on a cloned state. Their answers never feed the acting agent, and the probe does not modify its real state. Report them separately from closed-loop success; high fact-probe accuracy can coexist with poor action selection.

## Cost and state accounting

Cost per correct session = total measured resource use over all assigned sessions / number of strict successes. If there are no successes, report undefined/infinite rather than dropping failures. Report time and energy, if measured, separately; do not convert GPU seconds to currency without an explicit price basis.

Include observation processing, memory writes/reads, planning/decision computation, generated action tokens, tool orchestration overhead, retries, state serialization and restoration. Report end-to-end wall time, model/device time, p50/p95 decision latency, prefill throughput, single and batched decode/decision throughput, and training cost. Separate simulated tool service time from model overhead, but also report the full wall-time result.

Persistent per-session memory includes all recurrent tensors, values, keys/fingerprints, occupancy/version metadata, graph links, pending-action records, retained prompts, summaries and serialized state. A Python dictionary or replay transcript is not free. Report logical bytes, owned backing storage, serialized bytes, peak temporary workspace and total process/device residency separately. Model parameters and optimizer state receive their own accounting.

Use an initial common state-budget frontier at 8,736 bytes (the current COG reference), 32 KiB and 128 KiB where architectures can support it. The addressed candidate must fit its metadata within its declared budget. Report the architecture at its real allocation if it cannot match a point. No growing transcript may be silently retained outside the budget.

## Controls and fairness

| Control | Purpose and constraint |
|---|---|
| Unlimited exact store with oracle operations | Correctness ceiling for A; includes lookup/update logic but is not byte matched or an end-to-end agent baseline |
| Capacity-limited exact store with oracle operations | A memory-mechanism baseline at the same state bytes, with explicit eviction/protection semantics |
| Same parser/controller + capacity-limited exact store | In B/C, separates storage errors from parser/controller errors; all parser/controller costs count |
| Current native COG | Existing update/read mechanism under the same task interface and training exposure |
| Independent reads and pair reads | Reassess study-003 variants for task continuity; do not assume language ranking transfers |
| GRU and attention reference | Matched task training and recorded resource frontier; attention history/KV bytes and any truncation/recomputation count |
| Appropriate public SSM/BDH reference | Later external architecture comparison once exact implementation, training recipe and state/cost accounting are qualified |

Parameter matching, state-byte matching, training-exposure matching and latency matching are distinct comparisons. Report which resource is matched and show the others. An exact store provided gold addresses cannot be ranked as an equivalent-information raw-text agent. Compare attention at the same state budget and also its unconstrained quality ceiling; identify any lost history caused by truncation.

## Training requirements and attribution

The next learned-agent study must carry state across chunks within a session and reset it only at a declared session boundary. Record truncated-backpropagation length, state detachment, memory-write gradients, routing estimator and all supervision. A long-history test following only 128-token state-reset training is an explicit extrapolation test, not proof that long memory was trained.

Use at least three independently trained seeds for a qualified architecture claim. If continuing one pretrained checkpoint, label the results continuation-seed evidence and preserve that shared-pretraining limitation. Match observation/decision exposure and data order within seeds. Count all auxiliary memory/control losses, labels and oracle side information. Select hyperparameters on development sessions only.

To attribute a benefit to memory, include state reset/removal at known boundaries and correct-versus-mismatched address interventions that actually change retrieved bindings. A pair-list permutation of a complete averaged graph is not a valid relation ablation. Any intervention is a diagnostic on co-adapted weights, not a substitute for a retrained ablation. Rewiring or mismatch must preserve the stated raw-content/control access if the claim is specifically about relations.

## Candidate acceptance gates to freeze before evaluation

1. **Correctness gate A:** no wrong binding, stale overwrite or duplicate effect in all declared supported-capacity deterministic cases; overflow must produce the declared rejection/eviction behavior rather than silent corruption. Streaming, chunked prefill and serialize/restore semantics must agree within the prescribed numeric/semantic tolerance.
2. **Task-continuity gate B/C:** at least 95% strict session success at every supported length band and at most 1% false-completion and prohibited-action rates, with at least 90% coverage on opportunities that have a resolvable action. These are provisional product targets; report confidence bounds and raw counts, and do not claim the population meets a threshold because the point estimate does.
3. **Length retention gate:** at fixed working-set size, longest-band strict success must be no more than five percentage points below the shortest-band result; report the paired interval. Passing this gate alone cannot compensate for poor absolute success.
4. **Comparative benefit gate:** demonstrate a positive paired strict-session-success difference over the existing native control across independent seeds, or comparable success with a predeclared meaningful resource saving. Do not promote an arm solely for better language loss or a small average probe improvement.
5. **Serving gate:** retain a bounded measured state and report p95 decision latency plus cost per correct session. A quality gain must be judged against these costs. No general serving-efficiency claim before GPU prefill/decode/batching and restoration costs are measured.

Freeze the exact statistical contrasts before scoring. Pair sessions across models. Report each seed and uncertainty with sessions nested within training seeds; correlated decisions within a session are not independent samples. With only three training seeds, expose seed variability and the limited precision rather than treating a very narrow event-level interval as robust architecture evidence. Apply or explicitly decline a predeclared multiplicity correction for the primary contrasts.

The first useful deliverable is a working, auditable task simulator and separated A/B/C interfaces. A high oracle-memory score is an implementation result. Only learned closed-loop execution can establish that COG remembers and stays on task as an agent.
