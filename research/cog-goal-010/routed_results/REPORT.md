# Frozen-checkpoint behavioral test of per-layer direct addresses

The address change left every action, scope choice and accepted start unchanged across 960 matched trials. The 24 task templates each contributed four possible revised goals, tested at five delays with neural-only memory and the controller’s own record store. The checkpoint trained under shared routing was loaded byte-for-byte in both modes.

| Distractor events | Neural-only accepted starts, both modes | Own-store accepted starts, both modes | Neural-only scope correct, both modes | Own-store scope correct, both modes |
|---:|---:|---:|---:|---:|
| 0 | 3/96 | 24/96 | 24/96 | 24/96 |
| 64 | 3/96 | 24/96 | 24/96 | 24/96 |
| 256 | 1/96 | 22/96 | 24/96 | 23/96 |
| 1,024 | 0/96 | 20/96 | 24/96 | 24/96 |
| 4,096 | 0/96 | 19/96 | 24/96 | 24/96 |

Neither model answered all four goals correctly for any template at any delay or memory condition. The own-store condition returned the correct version-two policy record on all 480 trials in each model. A successful retrieval therefore coexisted with frequent downstream choice errors.

Post-action neural state digests changed on 928/960 paired trials. All 960 pairs produced identical recorded action and scope score vectors, actual read traces and final observation hashes. The modified state reached the end of the task on most trials without changing those two scores. The separate history test established that a second-layer address can respond to prior state. These rollouts tested the behavioral effect of plugging that mechanism into an existing checkpoint. Testing whether training can teach useful slot selection requires a fresh matched fit.

The comparison matched template, revised and initial scope, current candidate order and distractor-prefix digest before pairing. Each row’s chosen scope and accepted start were independently recomputed from its action, candidate permutation and selected index. The neural-only final observations also matched byte-for-byte across modes. The 960 repeated conditions describe 24 templates.

The candidate rows, original-panel identity, matched-cell comparisons and all relevant source hashes are in the accompanying files.

| Identity | SHA-256 |
|---|---|
| candidate_checkpoint_sha256 | `28225f51c38006c03db555a4645c0879106b89a1f5626fef92da94e4a5f0c273` |
| routed_model_source_sha256 | `b0e64a84b43d3992f5f621669a2f1d6f50f79a4445fe62d3932165db1de475ac` |
| study_driver_sha256 | `4839dd9cab13d1c0aea22cc249fd2630402474c42f4523f3eee45aca1f04a4b8` |
| intervention_runner_sha256 | `d47158899c6d9fb875e30c30f62e6441e3db24f8141ea341dca79b379f461eba` |
| original_panel_sha256 | `83f3cd36fe93d15b948fcd8d5e8339e477e8d48c09f3ff2d1b83c19360586d31` |
| candidate_panel_sha256 | `8baa41ff9e45b4441ec006f97ec1a68d8d6116a4e9c1bbcc9e5aae38d2e0ff6b` |
