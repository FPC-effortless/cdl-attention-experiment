# Observation and target contract review: COG006

**Action-scope targets are identifiable from public history. Candidate permutation does not make them intrinsically ambiguous.** No feature/label alignment or padding-mask defect was found. Two qualifications matter: the supplied query protocol refreshes the policy only four observations before action, and payload supervision is conditioned on the expert's action while scope-error scoring is conditioned on the model's action.

This was a source-only audit of observations.py, environment.py, models.py and train.py, with a second reviewer independently checking supervision and TBPTT. No model was run, no task panel generated, and no 008 outcomes inspected.

## Constructive identification of the target

At action time, environment.py:130 constructs exactly four distinct candidates: (0,0,0,0), (1,0,0,0), (2,0,0,0), (3,0,0,0), then shuffles their positions. observations.py:49 exposes the complete current ordered array. Dividing these small integers by 16 is exact in FP32.

Given remembered scope value s and current candidate array C, the correct index is the unique i satisfying C[i,0] = s. The model must retain the scope value and bind it to the current index; retaining a previous candidate index fails because every refresh reshuffles candidates. The target is random before seeing the candidates, but deterministic given the scope and current candidates.

The correct scope is public when policy packets arrive: the encoder includes source, event type, version, field, payload and revision flag (observations.py:34). The world updates scope only for a newer user policy; external-source and stale packets do not change it (environment.py:154). A constructive controller can retain the latest trusted policy version and scope, then perform the unique candidate match. The initial policy packet also exposes the initial scope. No new hidden scope is introduced at action time.

## Exact read-to-action trace

With correct writes and reads, the actual record store supplies a short path to the scope. Every query first requests global policy (environment.py:176), then four further reads. A job query proceeds as follows:

| Observation | Receipt currently visible | Read requested now |
|---|---|---|
| Read request 0 | None at query start | Global policy |
| Read request 1 | Actual policy result: scope and budget | Global usage |
| Read request 2 | Actual usage result | Current job |
| Read request 3 | Actual current-job result | Prerequisite A, if any |
| Read request 4 | Actual prerequisite-A result, or None | Prerequisite B, if any |
| Action | Actual prerequisite-B result, or None | None |

The policy receipt appears at read request 1. Action follows four observation transitions later: requests 2, 3, 4, then action. Global completion queries use policy plus four task reads and have the same distance. There are no distractors inside this read sequence. Sources: environment.py:219 and :290; observations.py:50.

Therefore, with a correctly maintained/read policy record, a 4096-event distractor setting does not require retaining an unrefreshed neural scope for 4096 events. The controller/store system must preserve the record, then the controller must bind a freshly retrieved scope across four transitions. The approximately 69-step upper half-life of the separate recurrent channel does not itself explain the observed short-delay binding failure.

## Missing or corrupted reads

Receipts reflect the model's actual operation, owner and field selections. A wrong read can return None, not-found, or another record; a wrong predicted update payload really corrupts the store (environment.py:219 and :233). The latest receipt replaces the previous one. The encoder does not secretly retain a policy summary.

The immediate action observation alone is generally insufficient: its latest receipt can describe a dependency, and its four candidate values do not identify which scope is authorized. That is an intended recurrent burden. The full prior public history still contained the trusted policy. Forgetting it internally and corrupting or misreading its stored copy is a controller failure, not an unidentifiable target.

Receipt candidate_index refers to the owner position selected on the previous read. Owners are reshuffled before the next observation; interpreting that old index against the current list would be an invalid shortcut. Receipt field/entity/payload features also exist, so scope recovery does not require that shortcut.

Neural identity features retain only eight low bits; exact IDs remain in the adapter (observations.py:30). They can collide and do not establish arbitrary exact identity binding. Here, supplied global-policy read instructions and candidate roles identify the intended read, and scope is an explicit small integer. Identity truncation does not make the scope-to-candidate match ambiguous.

## Supervision and scoring

Teacher generation records observe() and expert_targets() before step() (environment.py:323). Labels and features consequently use the same current candidate ordering; no off-by-one permutation mismatch was found.

Action payload labels are active only when the expert action is start or done; otherwise they are -100 (environment.py:196). The original payload loss pools these delayed-scope labels with update-copy labels and averages over active targets (models.py:180). Padding and excluded final-exposure positions are correctly masked to -100 (train.py:110 and :232).

Own-choice scope errors are counted whenever the model chooses start or done (environment.py:258). A mistaken start on an expert-wait/skip/decline event can therefore incur a scope error although that event's payload was not supervised on the teacher trajectory. This is a conditional-head/objective-distribution difference, not a contradictory target or demonstrated masking bug. Aggregate scope errors should not be interpreted as pure scope-retrieval errors on otherwise-correct actions. Conditional scope accuracy remains a separate useful measure.

## TBPTT

Training carries state values forward but detaches gradients after each 128-event optimizer chunk (train.py:223, :234 and :241). Boundary crossing cuts credit assignment; it does not erase forward memory. The four-transition policy-receipt path crosses a boundary when action has zero-based chunk offset 0–3. Other positions keep that local path within the chunk. This is not an estimate of boundary frequency; action offsets need not be uniform. Older policy-update credit paths may be much longer.

Source inspection cannot identify truncated gradients, loss imbalance, representation or optimization as the cause of the learned failure. It does rule out random candidate permutation as an intrinsic ambiguity in the target contract.

## Scientific implication

The narrower failed capability is retaining an available policy value and rebinding it to current candidates, amid possible store errors and teacher-to-own-trajectory distribution shifts. This benchmark combines durable external records with a short prescribed read-to-action pipeline. Its long delays test that complete system; they do not isolate unrefreshed long-horizon neural retention. No frozen protocol was changed by this audit.

All 18 frozen source files matched the launched build receipt during this audit. Reviewed source identities:

| File | SHA-256 |
|---|---|
| environment.py | bf0f2be0c6bc5c86ca83646d16d5e479295a811a06446421a9450a8e07615c98 |
| observations.py | 8f37731e307820c2093c1f67d1ad162bb9a4b5254c30f098575feabe683f8f3e |
| models.py | 4b49690ebc77bbccb7db04c6e2f77c83c2be151e15f660cec2dda812a3fb8cd5 |
| train.py | bd50581fb9ccf4b60e742ef66fe225b165f5aad0254ae895f2e562231b702c77 |
