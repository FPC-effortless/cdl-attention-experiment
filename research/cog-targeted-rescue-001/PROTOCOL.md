# COG-TARGETED-RESCUE-001

Locked 2026-12-10 before neural replay. Exploratory mechanistic follow-up to MATCHED-OUTCOMES-176; no training, architecture promotion or protected TEST access.

## Scope
Use the nine exact downstream terminal checkpoints (U, U_ctx, A0; seeds 9001, 9011, 9029) from run 46102495624 at source c309d970e82ec2e18f14da0d0fd4649b909d049d. Verify archive digests, terminal weights, evaluation checkpoint identity, source hashes, corpus manifest and dev-member hashes. Instantiate terminal model structure directly with strict state loading; no pretrained-parent replay is claimed.

## Sampling and controls
Primary exploratory panel: first four episode indices in each original task × length × template cell, fixed without consulting outcomes: 96 pairs/model, 864 across nine checkpoints. Historical development identities, not independent held-out generalization. Original unrestricted 256-byte argmax is the primary answer. Retain endpoint and complete-pair correctness separately. Require matching input digests and record discrepancies from stored native predictions. Thread count 4 and deterministic PyTorch; environment differences disclosed. Full-state swaps are consistency controls, not semantic proof.

State interventions at the prefix/query boundary: exchange protected target rows, other protected rows, background memory, fast recurrent vectors, temporal side state, or contextual router state between the two matched histories, separately. All other state remains recipient state. Swap correctness is scored against donor answers; incidental/irrelevant-state control is the other-row swap. For ordered-role tasks both changed target rows are considered relevant; remaining rows form the control. Record baseline correctness, prediction flips, original-target and donor-target accuracy. A0 protected-row removal is a no-op control.

Privileged diagnostic interventions (never reported as learned capability): force only the final query's read role, only its correct address, and both; force annotated record completion write role/address (leave learned payload), then add final query correction; finally force annotated write role/address/payload plus final query correction. Intermediate query tokens retain natural routing. Role/address/payload overrides use one-hot-like logits (+30/-30). Sparse annotated endpoints only. Compare with identical forward without overrides, which must match original Router logits/state within 1e-5 on a preflight example.

Measure learned role/address correctness at record marks and final query, and ambiguity of five-byte suffixes across required semantic identities. Structural collisions show insufficiency of that routing interface, not absence of information elsewhere. Observe protected target-row code discriminability under the model's own payload-map codebook (nearest Euclidean prototype; descriptive, not a fitted probe).

## Interpretation
Query correction rescue supports retrieval/control bottlenecks. Additional write correction rescue implicates encoding/writing. Failure after idealized write/read interventions leaves answer decoding, intermediate overwrites and composition unresolved; it does not isolate any one of them. Component swapping can be off-manifold; positive effects require controls and replication. No fit credit. No claims about full language retention, quality-matched speed, or unified architecture readiness from this panel.

## Completion
Preserve executable code, source identities, per-episode outputs, aggregate and seed-level metrics, actual runtime and replay discrepancies. Keep original private checkpoint/prediction/corpus bytes out of public code publication. A separate outcome-selected positive-control panel may replay all A0 successes with matched COG episodes, clearly labelled descriptive and excluded from primary rates.
