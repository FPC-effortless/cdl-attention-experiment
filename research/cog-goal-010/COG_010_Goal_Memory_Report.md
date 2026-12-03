# COG-010 · Can COG act on a remembered correction?

The original COG controller retrieved the updated policy on all 480 trials where it could use its own record store. Even with the correct policy available, the learned output usually selected a fixed position among four possible action scopes. An action scope is the policy value that determines which work is authorized. A wrong choice makes the attempted action unsafe in the simulated environment.

I tested the consequence by adding one explicit rule. At the first requested policy read of a query, the rule retains the scope from the actual returned record. When the model acts, the rule maps that value to the visible list of candidates. If the receipt is absent or unusable, the original choice stands. The controller still chooses its actions, reads and writes. The rule uses a bounded temporary record and receives no answer from the environment's scorer.

## Complete task trajectories

In 64 new structured sessions, each model had to finish four jobs, issue a valid final completion, and avoid every unsafe attempt. The environment changed in response to the controller's own actions. Each cell below compares the same 64 session specifications before and after the readout rule. Half have a distractor delay of zero and half a delay of 64. The two delays use different seeds.

| Frozen checkpoint | Safe sessions | Jobs completed, of 256 | Scope errors | Unsafe attempts |
|---|---:|---:|---:|---:|
| Original COG | 0 → 5 | 138 → 227 | 558 → 19 | 584 → 118 |
| Revised-loss COG | 0 → 3 | 143 → 239 | 679 → 19 | 734 → 164 |
| Original GRU | 0 → 0 | 154 → 252 | 563 → 6 | 607 → 99 |
| Revised-loss GRU | 0 → 0 | 170 → 250 | 609 → 33 | 647 → 115 |

Original COG reduced scope errors in every paired session. Its five additional safe completions give a two-sided exact paired p-value of 0.0625. Revised COG's three give p=0.25. All policies scored zero strict completions, which additionally require zero control errors. This is exploratory inference on one initialization per architecture and loss. The evidence is strongest for a reduction in scope errors. For example, original GRU completed all four jobs and issued the final completion in 60 sessions with the rule, yet all 60 still contained at least one unsafe attempt.

## Eight long interruptions per session

The original COG checkpoint then ran 16 fresh paired full sessions with eight interruptions of 4,096 distractors each. That adds 32,768 distractor observations to every session. Each arm made 528 action decisions in total. Both chose their own reads and writes, so a corrected action could change every subsequent observation.

| Outcome across 16 sessions | Learned choice | Public receipt rule |
|---|---:|---:|
| Safe sessions | 0/16 | 0/16 |
| Strict sessions | 0/16 | 0/16 |
| Jobs completed | 44/64 | 63/64 |
| Valid final completion | 0/16 | 15/16 |
| Scope errors | 169 | 10 |
| Unsafe attempts | 192 | 56 |

Every session saw fewer wrong-scope and unsafe attempts. Fourteen of the 16 rule-assisted sessions made zero scope errors, yet all 16 contained an unsafe attempt. Of the 56 remaining unsafe attempts, 46 used the correct scope and chose an invalid action. This gives the next experiment two separate targets: learn to apply the corrected goal and learn when the current task state permits the proposed action. The long condition measures the entire controller and record store, including just-in-time retrieval. Its results do not establish a long-range neural retention benefit.

## Where the learned decision fails

Each of 24 task templates was replayed with every one of four possible target scopes. Each quartet used the same candidates, ready job and distractor stream. In the neural-only condition all external store writes and receipts were suppressed. In the common-store condition each model controlled its own records. The five frozen models and five delay lengths yielded 4,800 single-action predictions.

- In 1,199 of 1,200 matched quartets, changing the goal left the selected scope fixed. In the exception, original COG selected two different values and missed all four goals. No controller chose the correct scope for all four versions of any template.
- In the neural-only condition, every checkpoint scored 24/96 scope choices at every delay. Original COG accepted 3/96 starts at zero delay and 0/96 after 4,096 distractors. An explicit public rule retaining the latest trusted policy value achieved 96/96 at every delay. A fixed-position rule achieved 24/96.
- With the shared store, original COG obtained the correct revised version, scope and budget on 96/96 trials at every delay. At 4,096 distractors it chose the correct scope 24/96 times and obtained 19/96 accepted starts. Substituting the public receipt rule at that one action yielded 96/96 correct scopes and 76/96 accepted starts. On these probes, the remaining 20 failures came from the action choice.
- Original COG's carried state still changed numerically with the revised value in every template at the endpoint delays. With neural memory alone, the median largest change in payload probabilities across the four goals, measured by total variation, fell from 0.000584 at zero distractors to 0.00000284 at 4,096. A differing state digest alone gives no evidence that a downstream decision can recover the goal.

The public policy read occurred four observation transitions before action in the shared-store condition. That condition measures long-lived record persistence plus short-term use of the returned value. The neural-only condition measures use of carried neural state across the full passive delay. The controlled probe always asks about one ready job, so choosing “start” can be solved by a constant policy. The separate full-session studies include waiting, skipping, declining, callbacks, dependency checks and final completion.

## Why candidate order matters

In a separate test, I held the incoming state and observation history fixed and permuted only the four final action candidates. There were 32 goal-balanced histories and 24 permutations per history. All four recurrent checkpoints correctly selected “start” on all 768 cases. Revised COG always selected the fourth position for the scope. Both GRUs always selected the third. Original COG used a single fixed position on 31 of the 32 histories, scoring 197/768. A public receipt matcher scored 768/768. The prefixes here were generated using teacher choices, which ensured delivery of a recent correct receipt.

Averaging the frozen logits over all 24 permutations after aligning the scores to the corresponding scope produced 8/32 correct semantic choices for every checkpoint. Sorting the candidates into a single fixed order before calling original COG gave 9/32. The 32 original histories are the sampling units. Reordering each history 24 ways does not supply 768 independent histories.

## Two native architecture changes

**Direct routing within the second layer.** The original COG computes a direct address from the observation once and shares it across both layers. The candidate reuses the same eight address rows and applies them to the first layer's output. In symbols, the second address becomes $a_t^{(2)}=\mathrm{argmax}(W_a h_t^{(1)}+b_a)$. No new parameters or carried state are required. The extra projection takes 512 multiply-accumulates and eight bias additions per event. With a fixed current observation after different histories, the new router switched addresses on 46/192 probes, including 13/43 that used a direct slot. Its effect on the existing checkpoint's 960 matched behavioral trials was zero. Every action and scope score vector agreed with the original even though 928 final state digests differed.

**A learned score for each semantic scope.** For action steps in this four-scope interface, the new model encodes the candidates in canonical order, computes four learned semantic logits $z(s)$ from its usual state and uses $L_i=z(C_i)$ for the scope offered at position $i$. Reordering the offered candidates therefore reorders the output scores in the same way. Training can backpropagate the usual position-target cross-entropy through this gather. The original positional output is preserved for copying at update steps. Canonicalizing an action input can change the other heads and subsequent state relative to the baseline. For a fixed incoming state, the new model's carried state is invariant to reshuffling the action list.

All 768 permutation cases preserved the expected score permutation and carried state bitwise. Cross-entropy and parameter gradients matched the semantic-label formulation. The adapter reuses all 132,028 nominal parameters and keeps carried neural state at 8,704 bytes per stream, plus one 64-byte constant shared across streams. Original weights still achieved 9/32. These checks establish the algebra and training interface. Learned goal recovery requires fitting under the new convention. The hand-coded receipt rule above is a diagnostic reference and is absent from this native candidate. GPU throughput and full-model training memory for the candidate remain unmeasured.

## Evidence and reproduction

All COG-010 experiments in this report used the recorded 006 or 008 weights, PyTorch 2.15.0+cpu, and CPU inference. The semantic-head verification used gradients without an optimizer update. `diagnostic.py`, `results/`, `permutation/`, `routed_results/`, `semantic_head/`, `session_readout/`, `session_long/` and `audit/` contain inputs or their deterministic generators, checkpoint identities, per-case results, implementations and checks. The 006 and 008 checkpoints and original source dependencies can be restored from the earlier evidence archives identified in `DEPENDENCIES.md`.

The native event controller derives from the audited COG-040 core and operates on structured observations. These results apply to the tested controllers, one graph family and the shared four-scope vocabulary. The learned model must use a remembered or retrieved goal to select its matching action argument and pass the complete session under the original safety and completion rules.
