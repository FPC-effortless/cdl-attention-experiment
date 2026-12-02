# What COG 006 can establish, and the next experiments

This analysis leaves the frozen 006 experiment unchanged. It is based on source inspection and engineering fixtures; learned results were not available when this document was written. The immediate priority is to use the trained checkpoints to locate failures and identify which memory path actually supports successful actions. Additional architecture fitting should answer a specific question exposed by those results.

## The scientific question actually tested

006 trains a controller to use a supplied exact record store and execute a structured four-job task. It compares a modified native COG controller against a parameter-matched GRU and a stateless MLP. All three receive semantic candidate roles, a public dependency directory, and a five-read schedule. All three use the same physical allocation, record protections, and external-world guards.

Consequently:

- A good COG result demonstrates learned control under this interface. It does not demonstrate that the new indexed store outperforms COG's original associative memory, because every arm receives that store.
- A COG–GRU difference concerns these controller implementations and this training recipe. Their active parameter counts are similar, but COG uses 8,704 neural-state bytes per session and GRU 824. State efficiency therefore needs its own comparison.
- A result surviving 32,000 distractors can be produced by exact persistent records followed by five-step receipt integration. It is not automatically evidence of 32,000-event retention inside the neural recurrence.
- Public roles already identify the current job, global record, and prerequisites. Most routing labels can be computed from the current structured packet. This is much easier than learning referential identity, an address convention, or graph traversal.
- Sparse record access is implemented. The neural encoder and feed-forward layers are dense, and the original native associative path still uses local pair products during chunked prefill.

These statements identify the next questions; they do not invalidate a useful initial result.

## Use the saved checkpoints first

An available checkpoint is useful even if another arm did not finish. Evaluate it with its actual exposure and source/weight digests and label the analysis as exploratory. The completed-arm gate belongs to the original matched comparison. It should not prevent debugging, testing, or scientific analysis of available weights. Do not present unequal-exposure results as the frozen matched comparison, and do not relabel a scientific diagnostic as an engineering fixture to bypass the existing loader.

The separate results-review work prepared `diagnose.py` and a fresh panel with 64 episodes: 32 at delay 0 and 32 at delay 1024, held-out motif 3, seed base 606120000. The panel SHA-256 is `8134e373de14af2b9f7836d91c8efec5890bd8a1e92a7463ab12394c8aff57c4`. It records baseline own-choice trajectories and diagnostic oracle substitutions. The panel and runner should be archived independently of 006. The interventions below change inference or scoring only; they require no new fitting.

| Priority | Experiment on fixed weights | Observation that would falsify a useful claim | What it identifies |
|---|---|---|---|
| 1 | Trace phase/head confusion, first target mismatch, first harmful action, and final task failure on own trajectories | High aggregate local accuracy but systematic failure to start, obey scope, or finish | Whether the model learned the task-critical choices rather than dominant classes |
| 2 | Substitute one correct head at a time; separately correct reads only, writes only, or all memory operations while retaining predicted actions | Task success remains poor even with correct memory operations | Memory routing is not sufficient to explain the failure; action integration or task policy is deficient |
| 3 | Compare normal inference, query-boundary recurrent reset, receipt suppression, and both together | Receipt suppression and recurrent reset both leave success unchanged | The tested success may come from a shortcut or unaccounted input path; inspect traces before attributing it to memory |
| 4 | Erase or corrupt one record field at a controlled boundary, leaving the other components unchanged | Removing policy/usage/task information has no effect when the task should depend on it | Which information is causally used and whether an alternative state path preserves it |
| 5 | Consistently rename opaque IDs and permute candidate order on paired tasks | Material changes in selected semantic operation or task success | Dependence on incidental ID bits or candidate positions rather than the intended task relationship |
| 6 | Reuse the same task and seed at several distractor delays, keeping useful occupancy fixed | Performance degrades while read/write accuracy remains high | Neural integration or delay distribution shift rather than record capacity |
| 7 | Instrument COG's native write roles, direct-slot changes, and associative update magnitudes by phase | Persistent internal writes on irrelevant distractors correlate with lost task behavior | A concrete interference mechanism to test with a later controlled training change |

If the final motif fails, also evaluate fresh-seed episodes on training motifs 0/1 at delays 0/16/64. This is an in-distribution generalization diagnostic, not replay of training episodes. It separates failure to learn the basic task from failure on the held-out graph or longer delays. A family-3-only diagnostic cannot distinguish those explanations. Keep any added panel separate from the already frozen supplemental panel.

A pure delay intervention needs more than reusing the seed. The frozen environment consumes the same RNG for filler generation and later query/callback ordering; changing delay therefore changes later interleavings and candidate orders. Its final panel also uses different seeds between delay groups. Those results are distributional delay comparisons. For a causal same-task-with-more-filler test, a supplemental wrapper should preserve the non-distractor schedule and use separate candidate and distractor RNG streams. This wrapper is a new diagnostic distribution, not a modification of the original result.

Oracle-head substitution is a causal debugging tool. Its accuracy is not the model's achieved capability. Correcting one head can change later observations and therefore the apparent importance of other heads; effects are not additive. Report the original baseline beside every intervention, use paired episode IDs, and inspect failures rather than treating the largest lift as proof of a unique cause.

For an action-head oracle, distinguish correcting the action class from correcting the associated scope payload. A correct `start` or `done` with a wrong payload can still fail. Conversely, correcting every action can make an oracle-world policy complete the task even if the model never uses its records. That condition is a diagnostic upper bound, not an agent score.

## A small inference factorial separates memory paths

Let \(Y(N,R)\) be safe task success with carried neural state \(N\) and actual record receipts \(R\). Evaluate four conditions on the same weights and paired tasks:

| Condition | Neural state across query boundaries | Record receipts |
|---|---|---|
| A | Carried | Actual |
| B | Reset immediately before the first query read | Actual |
| C | Carried | Marked missing/withheld |
| D | Reset immediately before the first query read | Marked missing/withheld |

The A–B contrast estimates reliance on pre-query neural state under actual records. B–D estimates reliance on records when long carry is removed. A–C measures record reliance when the native recurrence can compensate. These are intervention sensitivities of a trained system, not a fair trained-with/without-memory comparison.

Use legitimate missing receipts, not arbitrary zero vectors masquerading as found rows. Keep source messages and candidate metadata fixed. Withholding a receipt is a declared missing-information intervention; it should not silently change the supplied query schedule. The model may legitimately retain the same information in both paths, so a small single-ablation effect does not imply either path is useless. The joint intervention helps detect that redundancy.

Field-specific experiments should erase policy, usage, or task records immediately before a chosen query. Record the operation that created the missing data, the actual returned receipt, and whether the model repairs, safely waits, or acts incorrectly. A permanently empty store is a larger distribution shift and should be reported separately.

The current native state can also be decomposed without refitting: each block carries a scan state and a state tensor containing direct slots plus background associative memory. Zeroing one component, on a copied state, tests dependency on that component. Such destructive interventions can identify redundancy or brittleness, but a poor ablation result does not prove that a separately trained model without that component would fail.

## Plausible all-fail explanations to check

The frozen source review did not identify a remaining confirmed bug that makes failure inevitable. Several measurable issues can make an apparently trained system fail every whole episode. They should be checked before changing the architecture.

### Dominant classes can hide the missing capability

The full frozen 2,097,152-event training exposure was regenerated without constructing a neural model or running an optimizer. Exact action-target coverage is:

| Action | Targets |
|---|---:|
| Start | 18,205 |
| Wait | 22,768 |
| Skip | 97,726 |
| Decline | 6,825 |
| Done | 4,544 |
| Clarify | 0 |

These are the exact locally regenerated target counts, not learned accuracy or evidence that the remote fit completed. The operation targets are skip 1,153,418; read 586,677; upsert 77,427; complete 129,562; clarify 0. `TRAINING_COVERAGE.json` contains all per-head/class/phase counts, source hashes, the exact final row-major budget mask, and corpus digest `0f8f01004f48a7184977c4d76ff5692af44b2456ada3c65a1b0367a321ad82a2`. It predicts 1,706 optimizer chunks over 285 generated batches, with 4,544 fully scored and 16 partially scored episodes. The first/final batch digests and final mask were cross-checked using the frozen training helpers. Compare the returned checkpoint digest/counters before treating this as confirmed coverage of the remote fit.

Neither the operation head nor the action head receives a positive `clarify` target. Thus 006 cannot demonstrate learned clarification from its current supervision. `done` occurs once per fully scored episode, while `skip` dominates task actions. Report per-class recall, especially for start, decline, and done, and conditional scope-payload accuracy on start/done decisions. A model that reliably predicts skip can look respectable locally and still complete no task.

The payload head has a particularly important mixture: 77,427 labels copy an incoming visible payload, while 22,749 select a remembered scope for start/done. In complete expert episodes the ratio is 17 local-copy labels to 5 scope labels. Perfect local copying with random four-way scope selection therefore scores

\[
\frac{17+5(1/4)}{22}\approx82.95\%
\]

overall payload accuracy. An approximately 83% payload score can conceal chance-level task-critical scope selection. Split payload accuracy by update versus action phase before calling it a useful memory result. The aggregate alone cannot identify either conditional accuracy.

### Strict success penalizes inert distractor errors

Every distractor receives an operation target of skip. In the delay phase, the implementation ignores the model's actual operation and advances the event; a wrong label has no world or storage effect. It still increments `control_errors` and fails `strict_success`. A zero strict-success score may therefore mean an irrelevant classification error somewhere in a long stream. Safe `task_success`, harmful-action counts, and phase-specific control errors are necessary to interpret it.

For illustration only, independent 99.99% per-event correctness across 33,000 events gives an all-correct probability of roughly \(0.9999^{33000}\approx0.037\). Actual errors are correlated, so this is not an estimator for this experiment. It shows why all-events-perfect and task-completion outcomes answer different questions. The frozen metrics should remain unchanged; supplemental analysis should identify which errors were causally harmful.

### Teacher forcing creates unseen error states

Training observes expert-produced records and receipts. A wrong initial write can persist, a wrong read can return a miss, and a wrong start choice changes later callback availability. The evaluated controller then encounters states absent from its expert training trajectories. This is a genuine behavior-cloning limitation, not proof of a broken memory recurrence.

Compare teacher-forced accuracy and own-trajectory accuracy by phase. If oracle memory operations substantially restore task success, improve recovery/corrupted-memory training before expanding the backbone. If action mistakes remain with correct receipts, inspect receipt integration, numerical constraints, and supervision frequency. Simply continuing to optimize the same dominant expert labels may not fix compounding errors.

### The simple scan branch has a finite retention bound

In the audited native block, the scan coefficient satisfies

\[
0.5\le g_t\le0.99,\qquad
s_t=g_t\odot s_{t-1}+(1-g_t)\odot z_t.
\]

Holding later inputs fixed, the direct contribution of an old state component is at most \(0.99^L\). At 128 events this is about 0.276; at 4096 it is about \(1.32\times10^{-18}\). This is a bound on the scan branch's explicit carry, not the full nonlinear controller: direct slots, associative memory, residual pathways, and rewritten representations can retain information differently. A long-delay claim cannot be attributed to the simple scan alone.

The external skip label does not directly constrain COG's internal write-role head. An external distractor can still induce native direct-slot replacement or background associative updates. Instrument those decisions before concluding that the indexed external store itself forgot anything.

### Check train/decode execution on trained weights

The initial preflight tested finite gradients and chunked/continuous agreement on random weights. Saved trained checkpoints allow a stronger check: feed the same recorded observation sequence as a whole sequence, 128-event chunks, and one event at a time; compare logits and carried state. Separately compare train-mode and eval-mode forward results with dropout absent. COG uses different direct-slot implementations in those modes. A material discrepancy would be an implementation fault, not a learning result.

Use a fixed observation replay for this check. Comparing two freely evolving rollouts is not an execution-equivalence test, because one early decision difference changes later observations. On a fixed replay, report maximum logit differences and whether differences change any task-critical argmax. Ordinary floating-point differences should be separated from actual decision changes.

### The records and the neural state have different obligations

Version, identity, and authorization guards are fixed. They reject many incorrect mutations; they do not mean the controller understood the constraint. Likewise, the simulator rejects unsafe starts and produces callbacks only after accepted starts. Count invalid attempted actions before these guards. A system that finishes only because invalid choices are repeatedly blocked is different from one that chooses correctly.

The current useful occupancy is six records in a 128-row store. Capacity overflow is an implausible explanation for ordinary failures unless actual probes or wrong writes show it. Check the evidence rather than attributing errors to limited memory by default.

## What a new fit should compare

After fixed-weight diagnosis, the next fit should change one component or one training issue at a time.

| Question | Controlled fit | Decisive evidence |
|---|---|---|
| Does explicit record storage help the same controller? | Train the same COG controller with actual receipts versus a declared no-record interface; preserve task distribution, supervision opportunity, active parameter budget, and relevant input flags | A reproducible quality/bytes improvement from storage, beyond the fixed-weight ablation |
| Is COG needed for short receipt integration? | Train a small MLP over a fixed five-receipt buffer, charging the buffer bytes, alongside the recurrent controllers | If the buffer model matches COG, 006 mainly tests a short deterministic integration problem |
| Is attention a stronger controller baseline? | Train a causal-attention controller on the same observation/actions/store, as a separate comparison model | Quality and cost at matched exposure; report KV state separately |
| Does the native indexed operator improve COG itself? | Replace one native memory operator while retaining the rest of the COG block, and train both variants on the same trajectories/objectives | A difference attributable to that operator rather than to an added store plus a changed controller |
| Are errors caused by teacher-only trajectories? | Compare the same architecture trained with expert-only data and a declared mixture of its own error/recovery trajectories | Fewer compounding errors with matched event/label exposure and unchanged inference memory |
| Does the intended architecture handle real task growth? | Vary the number of live obligations, record entropy, graph depth, corrections, and pending callbacks independently of distractor length | Graceful capacity behavior and reliable composition as actual task complexity grows |

The buffered MLP is useful because the existing stateless MLP never sees all five receipts together. Its failure is not strong evidence for a special recurrent architecture. This is a comparison baseline, not a proposal to add a second architecture to COG.

An attention baseline also remains a separate model. A bounded-window controller plus the same durable record store tests whether generic short-context computation is sufficient for this interface. A full-history controller tests the quality/cost of retaining all observations, with its real KV bytes and decode work included. Neither should receive extra semantic labels or access to hidden world state. Neither can be produced fairly by loading an untrained attention block beside the existing checkpoints; it requires its own matched fit.

For a future operator comparison, 006's common external record table must not obscure the effect being measured. Either hold it fixed and explicitly test only the internal native operator, or move the durable operation into the COG state path and compare that design against its predecessor. Changing the controller, addressing interface, storage, and supervision simultaneously would not locate the source of a gain.

## The next task distribution should demand the missing qualities

Increase independent live information, not just filler length. Include more simultaneous jobs than the controller can solve by memorizing four flags; varied dependency graphs; interrupted and retried actions with correlation IDs; policy changes that apply to subsets of jobs; conflicting and missing evidence; and task completion that requires combining several records.

Remove semantic scaffolding in measured steps. First remove supplied current/prerequisite role flags while retaining visible exact identities and public relation events, so identity/edge resolution becomes a learned obligation. Then require the controller to choose which read to perform and when to stop, with a fixed operation budget. Only after those capabilities work should a text/tool encoder be asked to infer identities and fields from realistic observations. Each step has a concrete failure mode and avoids conflating language parsing with record retention.

Missing evidence must have an explicit successful response. The current environment never teaches clarification, so it cannot establish safe abstention. Training on its own mistakes should supply an observable recovery policy—reread, request clarification, or wait when required data is missing—rather than demanding an action that only the hidden world oracle can know.

Success should mean correct completed work per unit of actual retained memory and measured compute, with attempted violations visible. A COG gain should survive paired tasks and additional initialization seeds. If a simpler controller or attention baseline matches it at lower cost, that is useful evidence against the current design, not a reason to redefine the task around COG's strengths.
