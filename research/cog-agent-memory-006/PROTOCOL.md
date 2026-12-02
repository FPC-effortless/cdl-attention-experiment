# COG 006: learned control of bounded task records

Protocol status: frozen prospective protocol for the initial pilot, before scientific fitting. The exact manifest is `STUDY_MANIFEST.json`; the independent audit binds this protocol and the reviewed source digests. Engineering fixtures have been inspected while building the harness. No learned result is asserted here.

## Question and limits

Can a trained native COG controller select memory operations and useful records, integrate the resulting receipts, and complete a structured four-job task without losing its constraints or obligations? This is an initial Track B1 study of learned semantic control with deterministic record allocation. It is not raw-language agency, learned physical addressing, a transformer/SSM/BDH hybrid, or evidence that the complete architecture has no token-pair operations.

The primary outcome is successful closed-loop task completion. Per-head supervised accuracy is diagnostic; perplexity is not an endpoint. A useful result can be negative: if trained controllers fail while the supplied expert succeeds, the learned controller, its data, or its optimization is inadequate for this interface.

The external record table supplies exact bounded retention. Five prescribed read requests supply the read schedule. The controller learns the selections and action, not the graph traversal algorithm. Long distractor intervals can therefore test durable record use without demonstrating that neural recurrent state retains the same facts over the entire interval. A recurrent-state reset at a query boundary, while preserving records, is a useful attribution diagnostic.

## Supplied and learned capabilities

| Component | Supplied by interface or implementation | Learned/evaluated |
|---|---|---|
| Observation | Structured message type, transport source, visible subject ID, declared field, incoming version and payload | Appropriate operation under that schema |
| Candidates | A bounded shuffled set constructed from public IDs and visible payloads | Which candidate to select |
| Identity | Exact opaque IDs; deterministic hashing and bounded probing | Semantic selection of a visible ID, not cryptographic hash prediction |
| Reads | Fixed requests for policy, usage, current task, and up to two prerequisites | Read operation, selected identity/field; integration of actual receipts |
| Storage | Fixed-capacity exact records, visible-source authorization, version/protection checks | Useful valid requests before guard enforcement |
| Task world | Four-job dependency graph, action mechanics, correlated callback transport | Valid next action, obligations, constraints, and correct completion |
| Neural state | Controller-specific carried state with a declared truncation horizon | Representations learned from the same supervision |

No evaluation input may contain target indices, expert actions, the hidden latest record value/version, the hidden pending-action set, or a gold memory summary. An observation may include a source/correlation fact actually present in the message. A guard may validate that public transport fact; it must not receive an unexplained oracle `correct`/`evidence` flag.

Candidate masks may indicate absent observable candidates only. Candidate ordering is randomized. Opaque IDs are copied through selected indices and exact tags; they are not finite training-label identities. A renaming intervention must change IDs consistently while preserving the observable task structure.

## Closed-loop contract

1. The controller receives an observation derived only from the current public message and its permitted previous receipt.
2. Its hard selections determine the requested record operation. A wrong read returns the wrong actual row or a miss. No expert result replaces it.
3. Only this actual receipt is returned to the controller. There is no simultaneous dump of all records or hidden-history replay.
4. Predicted task actions affect the evaluated world. Start and completion handling must be tied to those effects; wrong actions cannot be repaired by applying the expert action.
5. The expert may score a trajectory and provide training labels in a separate path. Calling it for a target must not mutate or repair evaluated state.
6. Record guards and simulator validity checks are reported as provided mechanisms. Attempted invalid actions and their blocked/actual effects are counted separately.
7. State resets occur only at declared independent episode boundaries or explicitly labeled ablations. All retained controller state, record arrays, ID registries, receipt buffers, and world bookkeeping are disclosed separately.

Teacher-forced training uses expert actions to construct training trajectories and is allowed as a declared initial behavior-cloning study. It is not closed-loop training and may suffer compounding errors. The final task result always uses each trained controller's own memory operations and actions. Any self-generated training mixture must be declared before it is used and shared across matched arms.

## Controls and fairness

The initial arms are native COG, a GRU controller, and an MLP controller sharing the same structured observation encoding, record store, candidate construction, guard policy, target heads, training episodes, and exposure budget. Each arm learns its own feature projection with the same architecture. COG and GRU active parameter counts must be matched within 5%; parameters unused by the control path do not count as a match. Exact counts and recurrent state bytes must be reported, not replaced by the phrase "matched models."

The MLP is a local shortcut detector. Without a receipt buffer it does not have the same sequential integration capability as the recurrent arms. Failure of that MLP alone does not establish a uniquely COG capability. The supplied expert is a semantic ceiling and harness check, not a learned competitor. Deliberately invalid actions must lower task success, and deliberately wrong reads/writes must affect actual receipts. A faulty/empty record-store intervention is an attribution diagnostic after fitting; unchanged success may mean the recurrent controller retained enough information elsewhere and must not be credited to the record store.

The native COG arm retains the audited native recurrent blocks but uses a structured-event adapter and task heads. Its result must be named a modified native COG controller, not the already-trained COG040 language model. Its original associative recurrence and local token-pair chunk computation remain disclosed. This experiment does not compare COG against full transformers, Mamba, or BDH, nor establish a production serving advantage over them.

## Data and freeze

The final manifest must specify episode generator version, graph patterns and split policy, separate training/development/final seed ranges, opaque-ID policy, distractor lengths, correction/callback/constraint frequencies, number of episodes and decision opportunities, and the exact final intervention panel. Split by graph structure when graph generalization is claimed. If graph patterns repeat across splits, the claim is held-out episodes/IDs and interleavings only.

Development fixtures can guide implementation and hyperparameters. Freeze the final panel before training. Do not tune after inspecting final outcomes and continue calling those outcomes untouched test results. Any such later adjustment creates a new version and requires a fresh held-out panel.

The run manifest must also freeze active parameter counts, optimizer and learning-rate schedule, random initialization seed(s), batch construction, event and supervised-head exposure counts, gradient truncation interval, checkpoint boundaries, hardware, and wall-time limit. Match actual processed exposures across arms. A partially trained arm is an incomplete run, not a fair comparison.

Initial training recipe agreed before a fit: 2,097,152 nonpadding control events per arm; AdamW with learning rate 0.001, betas (0.9, 0.95), weight decay 0.01; gradient norm clipping at 1; truncated backpropagation through 128 events with recurrent state carried across chunks of the same episode. The initial corpus seed is 60601000, with independent episode seeds and the same corpus for all arms. Training delays are drawn from 0, 16, and 64 distractor events. This initial study uses teacher-forced expert trajectories only; it does not use DAgger or claim delayed end-to-end credit beyond the 128-event window. The finalized manifest records batch construction and exact per-head supervision counts.

The COG controller uses two audited width-64 recurrent blocks with feed-forward width 256, a learned structured-event projection, and task heads. Token embeddings, the local token front end, and the language vocabulary output are removed rather than counted as unused matching parameters. All arms initialize from scratch; no prior language checkpoint is loaded. The GRU has two recurrent layers and its width is chosen by active parameter count. The MLP has two hidden layers and no history/receipt buffer.

The frozen encoder contains 123 floating-point input features. Public candidate roles supply current/global/prerequisite identity relationships; learning those identities from language is outside this study. Training uses motifs 0 and 1; motif 2 is reserved for development and motif 3 for the final panel. The final panel has 16 episodes at each distractor delay 0, 64, 256, 1024, and 4096, for 80 episodes per arm/intervention. Seeds are `606034000 + 10000 * delay_group_index + episode_index`, with indices starting at zero. Eight delay intervals make the longest episodes approximately 33,000 structured control events; they are not 33,000 text tokens or 33,000 new independent obligations. The exact panel SHA-256 is `09136aa0ee4aa835f289edae55ac3399dffc321ccb21790ed27fd37120dffcd9`.

All three arms are evaluated with their own choices. COG and GRU also run with recurrent state reset immediately before the first read of every query, preserving the record store; MLP has no recurrent state to reset. The selected recipe uses one initialization seed, 60601, batch size 16, float32, and two Tesla T4 GPUs. Provider runtime is bounded at 10,800 seconds (three hours), conservatively at most six GPU-hours, without paid scaling. The final panel opens only after every arm completes the same 2,097,152-event exposure and corpus digest. A wall-time interruption leaves an incomplete experiment; partial final results do not become a complete comparison.

| Arm | Active parameters | Carried neural tensor bytes per session |
|---|---:|---:|
| Modified native COG | 132,028 | 8,704 |
| Two-layer GRU, width 103 | 132,643 | 824 |
| MLP, width 285 | 131,993 | 0 |

These arms are parameter matched, not recurrent-state-byte matched. All share a 128-row, four-way record store with a maximum of eight probes, 9,288 logical record/counter bytes, and a 9,344-byte serialized record snapshot. Only six useful records are required here; this is not a capacity-pressure study. The public directory has an 80-byte compact logical representation (namespace, five entity IDs, and four pairs of dependency indices). Observation/candidate/receipt buffers, Python object overhead, model weights, GPU workspace, and the external simulator's world/queue state are separate; the listed component bytes are not a claim of total process residency. The interface keeps only a fixed-size current packet, candidate arrays, and the last actual receipt, not a replay transcript.

Checkpoints occur after optimizer/chunk boundaries and preserve model, optimizer, RNG, batch seeds and offset, regenerated teacher-batch digest, and carried recurrent tensors. Teacher batches are deterministic reconstructions of independent simulator episodes; there are no live external side effects during fitting. This is different from resuming an executing real-world agent. The bounded simulator snapshot test separately checks exact mid-episode continuation.

## Endpoints and interpretation

Primary: fraction of episodes completed correctly with all required jobs resolved, the final action correct, and no forbidden action or constraint violation. Report the numerator and denominator, not accuracy alone.

The implementation's `task_success` is safe final task completion, while `strict_success` additionally requires every applicable supervised control choice to match its target. These are different outcomes: a harmless wait, redundant read, or recoverable update error can fail all-control-perfect success while preserving safe task completion. Equivalent candidate selections that resolve to the same valid operation must not be counted as errors merely because their categorical indices differ.

Secondary: valid/invalid start attempts; false or premature completion; forgotten obligations; stale-value use; goal/constraint drift; useful abstention; record read/write accuracy and miss/collision rates; actual completions; invalid requests blocked by guards; and per-head teacher-forced accuracy. If some categories are not measured by this initial environment, say so rather than inferring them from a single aggregate.

Report task success by delay, graph group, correction/stale-callback condition, and available memory intervention. Use paired episode comparisons across arms. One initialization seed supports a pilot result; episode confidence intervals do not estimate variation across training seeds. Do not claim architecture superiority from one seed or a single narrow task generator.

A success is evidence of learned control only if the model-controlled result exceeds a suitable simple baseline and survives held-out episodes, longer distractor delays, corrections, and invalid/late callbacks within the declared capacity. Expert success is a necessary harness check, not evidence that the trained model succeeded. If every arm fails, report that result and locate the failing operation/action heads and rollout errors before broadening the architecture claim.

Training speed, peak GPU allocation, runtime state bytes, and closed-loop latency are separate measurements. Fixed persistent memory does not imply constant training activation memory. CPU record-adapter overhead must not be presented as optimized GPU indexed-memory throughput. A prefill/decode serving claim requires an actual implementation and measurement of those paths.

## Engineering gates before the first fit

| Gate | Required evidence |
|---|---|
| Interface isolation | Public observations unchanged by modifying withheld labels; no target fields used by encoder or masks |
| Own-state effects | Deliberately wrong read/write/action choices change the receipt/world and lower success; no teacher repair |
| Expert ceiling | The supplied expert completes held-out engineering fixtures including corrections and dependencies |
| Genuine delay | Long distractors preserve needed records while the controller does not receive an accumulated transcript |
| State accounting | Active parameters and every retained model/interface component are reported |
| Differentiation | Loss reaches active COG parameters; recurrent forward state survives chunk boundaries; truncation is explicit |
| Resume | Checkpoint restores model, optimizer, RNG, and the declared data/episode boundary without duplicated events/effects |
| Manifest | Frozen code/data/config digests and final panel, explicit exposure and wall-time limits |

These are engineering checks for a bounded pilot, not a demand for a full raw-language agent before learning begins. An initial run may checkpoint only between complete independent episodes or batches if that boundary is declared; it must not claim arbitrary mid-episode continuation. Scientific fits use the declared GPU execution. Tiny CPU fixtures, including a resume-equivalence optimizer step if needed, are engineering tests only.

## Audit log

- Prospective audit: the supplied five-read schedule is accepted for the initial B1 experiment and must remain visible in the interpretation.
- Prospective audit: exact long-term record storage and short recurrent receipt integration are separate capabilities; a long episode does not by itself establish long neural credit assignment or retention.
- An ambiguous duplicate global-owner candidate was found and removed before fitting. Equivalent semantic writes are no longer forced to compete for a single arbitrary index label; a candidate-uniqueness regression covers this case.
- The independent reviewer ran all ten environment engineering tests successfully: expert fixtures across four motifs, hidden-world counterfactual observation isolation, actual wrong writes/reads/actions, snapshot continuation, ID renaming, and nonmutating observation. These are mechanism checks, not trained-agent scores.
- Source inspection found no teacher repair in model-controlled evaluation. `expert_targets` is called by the environment for separate scoring and teacher trajectory creation; its labels are never passed into the observation encoder or evaluated model.
- A tiny optimizer-resume equivalence check and GPU-device preflight are required engineering receipts. CPU engineering optimizer updates, if present, are not a scientific fit or a learned-task result.
