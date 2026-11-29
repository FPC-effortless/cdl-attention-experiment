# COG-LR research thread: agent handoff

Date: 2026-11-29. Status: experimental, not canonical architecture qualification.

## Scope and custody
This is a technical reconstruction of the thread, not a verbatim chat export. It preserves the eight original ZIPs, reports, protocols, code, checkpoints, training logs and raw predictions. The archives are authoritative; avoid replacing them. All eight ZIP CRC checks and all 598 entries listed by their respective primary manifests were verified locally. This does not re-run the underlying training or validate every scientific claim.
GitHub destination: `FPC-effortless/cdl-attention-experiment`, isolated branch `research/cog-lr-thread-001-008-handoff`. Library original archives are at the root; organized index planned at `/Research/COG-LR-Thread-001-008/`. The repository is public; keep parent pretrained weights, raw evidence and binary checkpoints in authorized Library custody unless explicitly approved for public distribution. A later gate-lift or LR-009 campaign must be treated as separate evidence, not overwritten.
## Thread decisions and results
| Experiment | Main mechanism | Result and qualification |
|---|---|---|
| LR-001 | Native recurrence | 128 updates; HH/U 153/1280 (11.95%) with or without four latent steps; context removal and 782 answer-changing counterfactuals did not change top-1. All controls failed competence. |
| LR-002 | Context acquisition | Role/address/value supervision: HH/U structured operator 3584/3584 each on depths 1–7, plus 3584/3584 on non-bijective maps. Engineered composition, single seed; unmatched auxiliary controls. |
| LR-003 | Continuous execution | 36 fits; learned transition controller: 49152/49152 supplied-program outputs; hidden program search 28704/30720 (93.44%), learned recurrent policy 48.99%. Frozen memories, explicit operations; EOS stopping not effort allocation. |
| LR-004 | Verified branching | Learned width-4 beam 74.43% vs heuristic 59.74%. Equivalence + collision pruning: 16.82 vs 33.05 first-solution edges; 2498/2498 identifiable tasks, 86.67% overall. Engineered search. |
| LR-005 | Operator acquisition | 2041/2048 (99.66%) after one maximum-information probe; continuous replay agreement 12288/12288. Supervised associative acquisition 36864/36864 table reconstructions; terminal-only success 1/3 seeds. Local binary rules and predefined geometry. |
| LR-006 | Hidden geometry/depth | All hidden 1354/2048, supplied depth 1804/2048; 8x8 targeted probe 2042/2048. Fixed top-four screening failed (85.69% best). Larger probe uses more observed cells; exact search remains engineered. |
| LR-007 | Adaptive information policy | True hypothesis retention 100% with deterministic filter; learned probe 1018/1024 vs exact targeted 1020/1024; 48.37% fewer candidate cell updates per correct solution (component cost). Valid early-stop proposals 1509/1515; exact guard zero false unique, 1003/1024 verified coverage. Continuous larger-grid replay 12288/12288. Passive restricted ARC subset 0/40; not a full neural ARC score. |
| LR-008 | Mandatory autonomous discovery | A: raw demos only, COG delta 82.42% in-distribution, all four models 0% on withheld combinations. B: evidence-induced local linear operators 100% at four sweeps; untrained delta and ridge also 100%; nonlinear two-pixel 0/3072. Component only, full HH/U unqualified. |

## Original inspiration
BDH-CQ (Pathway, arXiv:2608.09888) reports 150M parameters, 29.5% pass@2 ARC-AGI-1 and about $0.0007 per task. This is the paper’s reported result, not independently reproduced here. Sources: https://arxiv.org/abs/2608.09888 ; https://github.com/lucidrains/bdh-cq (community work-in-progress, not official trained checkpoint); https://github.com/pathwaycom/bdh ; https://github.com/pathwaycom/arc-task-gen. Distinguish observation time from internal reasoning depth; protected source state, learned continuous transforms, candidate verification and adaptive stopping. Native reference: https://github.com/FPC-effortless/cdl-attention-experiment/pull/99 and pinned REPAIR-009 source at 99a97c1b2ff9c669f4e45356b02083d3bc29a621/research/math-repair-009/model.py.
## User directive and acceptance contract
Autonomous discovery is mandatory, not optional. No promotion for merely choosing from an engineered operator catalogue. Qualification requires raw observations/demonstrations and no ground-truth geometry, operator ID, supplied true depth, intermediate supervision, task-specific solver, or enumerated answer catalogue at inference. Training-only auxiliary supervision must be declared separately and matched across baselines; the strict autonomous-discovery arm uses input/output-only training. General inductive biases allowed, disclose and ablate.
| Objective | Gate | Current status |
|---|---|---|
| Correct hypothesis retention | ≥99% | Deterministic filter 100%, autonomous unestablished |
| Geometry | ≥95% recall | Variable-size filter 100%, learned-only unqualified |
| Depth | Competitive with exact search | Partial; acquired evidence helps |
| Active acquisition | Match engineered policy under equal budgets | Near target, 1018 vs 1020/1024 |
| Adaptive stopping | ≥98% valid termination | Initial proposal validity >98%, full autonomy unqualified |
| False certainty | Explicitly measure/minimize | Zero false unique with exact guard only |
| Continuous execution | Replay larger grids | 12288/12288 agreement |
| Passive public reasoning | Establish ARC baseline | Restricted 0/40, no trained end-to-end baseline |
| Efficiency | Cost per correct solution | Component cell-updates and CPU timing only |
## Next agent work
1. Recover the full evidence archives and verify SHA-256 before loading; do not treat a hash pass as scientific reproduction. Run the original protocols and audit scripts. Keep fixed holdouts sealed; do not select architectures using the test labels.
2. Nonlinear operator formation: compare native delta with bilinear/tensor-product or learned feature lifts, random/fixed lifts, kernel/ridge, GRU, GQA/recurrent-depth Transformer, and a parameter- and compute-matched BDH-CQ-style community reference. Use raw input/output only for strict discovery.
3. Test withheld operator compositions, displacements, palette permutations, variable-size multicolor grids, learned objects/relations, noisy evidence, counterfactual swaps, memory erasure, out-of-distribution depth and absence of task-specific enumeration. Measure exact grid accuracy, calibration, true-hypothesis coverage when defined, stopping validity, costs, and all failed seeds.
4. Integrate only after competence with complete HH and U at 1M and 10M; compare pretrained vs scratch with matched exposure, labels, train FLOPs, inference budgets, and measured wall time. Passive ARC: no extra oracle observations, no test feedback; freeze code and split before scoring; score all tasks, including unsupported.
5. Preserve source commit, protocol, RNG seeds, dataset hashes, checkpoints, predictions, independent audit and manifest for each new experiment. Report pass/partial/fail, not only successes. No claim of ARC score, BDH-CQ superiority, hardware superiority or production readiness until supported.
## Evidence inventory
| Archive | Bytes | SHA-256 | Primary manifest checks |
|---|---:|---|---:|
| COG-LR-001_evidence.zip | 32396842 | `a80872f92532722105bf7d2fa58f35c27d1ef50ac20387fd3c333d3c24250182` | 46 |
| COG-LR-002_evidence.zip | 32512896 | `12717ae4394178cc23bac875e31619ecfe26130f53220e142366b0cf68a8505c` | 67 |
| COG-LR-003_evidence.zip | 14091675 | `8ee7050bbf42540492850f1f8e05b925d2e0f8156d69c7f6ce230a133515b601` | 143 |
| COG-LR-004_evidence.zip | 10960772 | `25bd572f1ff8ce8dfd923628db640ea161a017c18b3e7360fc20f7f1830775c8` | 56 |
| COG-LR-005_evidence.zip | 10979177 | `6b466b309be4bbc673409974575b6ce0814270796b9a0a69f2a67c66b5252609` | 78 |
| COG-LR-006_evidence.zip | 12675557 | `5010eb81a7aabce584fb9bcb7cb84c12c127e42b278ea5524e11ab02af5ad7e0` | 60 |
| COG-LR-007_evidence.zip | 3084003 | `e2701a4ca09a3ac9b8d08d0108cf92c4370c1812de266ac111e6a65ea099fbce` | 56 |
| COG-LR-008_evidence.zip | 6510484 | `b20862ff27a1f9ef487b06fd2942981790fde8baf88533d199d0b70657e6782c` | 92 |

Full member-level checksums and exact Library snapshot IDs are in the private `COG-LR-THREAD-MANIFEST.json`. Source snapshot ZIP contains extracted per-stage own source, reports, protocols and manifests. Original ZIPs contain inherited dependencies and all binary/raw evidence. For LR-001 extract into `cog_lr_001/`; stages 002–008 extract at the workspace root. Restore each stage in a fresh isolated directory, or overlay in order only after checking duplicates for equality. Some original scripts use `/mnt/data` paths; adapt paths without changing mathematical logic. Use `torch.load(..., weights_only=True)` for tensor state dictionaries when supported. Do not load untrusted checkpoints blindly.
