# Independent goal correction audit

All five checkpoints failed to select all four revised scopes correctly in any quartet. Choices stayed constant in **1,199/1,200** quartets. The exception was original COG with its own store, template 0, at delay 256. It selected scopes **[3, 3, 3, 0]** for the true scopes [0, 1, 2, 3], missing all four. That cell scored **23/96**. The other 49 cells scored **24/96**. The first narrative summary overlooked this intermediate-delay exception when inspecting the endpoints. The underlying machine-readable cell counts were correct. The 96 observations within a cell represent 24 clusters of four deliberate interventions.

The original COG in the own-store condition received the correct updated version, including scope and budget, in 96/96 cases at both zero delay and 4,096 distractors. It selected the correct scope in 24/96 at both delays. With assistance from the common store it accepted 24/96 starts at zero delay and 19/96 after 4,096 distractors. With neural memory alone the corresponding counts were 3/96 and 0/96. Correctly retrieving a record and using its contents to select an action candidate are distinct outcomes.

## Reproduction checks

- Reaggregated 4,800 underlying model decisions, all 50 cells and all four goal choices in each of 24 templates. Recomputed every action and payload argmax from recorded finite logits, every selected scope from offered positions, and every accepted-start flag from action and scope. Checked read-step order and the counts of retrieved policy records against actual operations and returned receipts.
- All 24 candidate permutations occur across the 24 templates. The permutation within a template stayed fixed across corrections, delays, models and conditions. Neural-only runs had no receipts and their encoded final observation was byte-identical across all four revised goals, all delays and all models within a template. Every gap digest matched a separately invoked stimulus-generation pass. Own-store final observations likewise admitted at most 24 correct choices per 96 for a deterministic action-observation-only rule, based on the actual input digest groupings.
- Inspected the inference path. Learned controllers receive the frozen structured feature encoder output and their previous state. The evaluator uses separate RNG streams for gaps and the five-read query. The revision is observable by construction, and the corrected world scope enters only the environment guard and audit. The neural-only condition suppresses writes and returns no receipts. The own-store condition passes predicted operation, owner, field and payload into the original environment implementation. Teacher/action targets are confined to scoring.
- Independently ran three public-information controls through the actual environment action guard, producing 2,880 control decisions. At every delay a rule that maintained the latest trusted scope succeeded on 96/96 in both conditions. A rule that wrote the updated policy to its own chosen global record and later read it succeeded on 96/96 with the store and 24/96 without it. A fixed first-candidate rule succeeded on 24/96 throughout. All controls intentionally selected the ready job's start action. These are task-mechanics baselines. They neither estimate learning difficulty nor establish general agent competence.
- Compared serial execution of 64 distractor steps with a single 64-event prefill for the original COG and GRU, on two templates with all four target interventions and both receipt conditions. All 32 read traces, actions and scope selections matched; maximum final-head logit difference was 5.73e-6. This spot check supports the chosen prefilling shortcut on the tested fixtures.

## Interpretation

A target-insensitive choice can coexist with measurable target-dependent differences in hidden state or action logits. The results establish the absence of correct switching in the trained decision rule under these interventions. They cannot identify which component discarded task-relevant information or whether a suitable trained readout could recover it. The one-action ready-job task measures goal binding. The distractors are passive, the four scope values are drawn from the training vocabulary, and there is one initialization per loss/architecture. Full-session planning, noisy active interruptions and reliability on new domain tasks require additional evaluation.

Use verify.py with the five model names and results/rows.jsonl. The independent cell counts are in VERIFIED.json. The public rule codes and receipts are in rule_controls.py and rule_controls.json. The chunking spot check is in check_stream.py and STREAM_CHECK.json.

## Full-session readout replay

A second, exploratory comparison exercised the complete native environment on 64 new family-3 sessions. Every checkpoint ran each session twice. The intervention latched a scope from the first controller-selected read in each query when its actual receipt reported a found record in field zero. At action time, a deterministic rule chose the candidate matching the stored scope, with fallback to the learned payload head. This rule adds persistent information between the read and action. It uses the same external records and receives its inputs through public fields. When a read returns an outdated value, the rule can make an incorrect choice. Subsequent controller actions and observations depend on the world’s actual response.

| Checkpoint | Safe sessions, native → rule | Strict sessions | Scope errors | Unsafe attempts | Completed jobs of 256 |
|---|---:|---:|---:|---:|---:|
| Original COG | 0 → 5 of 64 | 0 → 0 | 558 → 19 | 584 → 118 | 138 → 227 |
| Revised-loss COG | 0 → 3 of 64 | 0 → 0 | 679 → 19 | 734 → 164 | 143 → 239 |
| Original GRU | 0 → 0 of 64 | 0 → 0 | 563 → 6 | 607 → 99 | 154 → 252 |
| Revised-loss GRU | 0 → 0 of 64 | 0 → 0 | 609 → 33 | 647 → 115 | 170 → 250 |

The two-sided paired exact test on safe success gave p=0.0625 for original COG and p=0.25 for revised-loss COG. These exploratory results warrant another independent session panel. Each model pair used identical seeds within a delay. Distinct seeds at delays 0 and 64 prevent a pure delay-effect interpretation. Recorded readout-use counts also cover non-scoped actions whose payload choice has no effect on acceptance.

An independent script checked all 16 recorded file identities, all 512 session rows and 256 matched pairs over 64 underlying task seeds. It derived success flags from completed jobs, final-done state, unsafe attempts and control errors and recomputed all metric totals and rates. The cell provenance hashes and output aggregates are in SESSION_AUDIT.json. Run verify_sessions.py after the complete session outputs exist to reproduce this check.
