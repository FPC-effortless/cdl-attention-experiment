# Woyengi research — start here

Updated 13 December 2026. This page connects the existing handoffs; it does not
replace their evidence or turn archived source into reproduced experiments.
Main was inspected at `d59cba0d1f02f1606df81fe8b368403022aa6944`. Recent work also lives on draft branches.

| Need | Entry point | Boundary |
|---|---|---|
| Study identities, immutable source pins and 223 source-hash records | [Public recovery crosswalk](research/recovery/CATALOGUE.json) | Navigation projection; unresolved dependencies remain explicit |
| Original CSM-008–019 recovery | [PR #65 frozen recovery guide](https://github.com/FPC-effortless/cdl-attention-experiment/blob/8dee1979664a7502f44eabd3ab6513e18d707d1d/RESEARCH_RESUME.md) | Open draft; original source remains outside main |
| COG-ATTN and weakness repairs | [Handoff](research/cog-attn-handoff/README.md) · [Continuation](research/cog-attn-handoff/continuation/README.md) | Archive, saved replay and independent refit are different evidence levels |
| Public-data COG-051–060 reproduction | [Commands and dependencies](research/cog-attn-handoff/continuation/cog-051-060/REPRODUCE.md) | Read its exact dataset and runtime restrictions |
| UNIFIED-020 artifacts | [Result](research/unified-cog-history/UNIFIED-020/RESULT.md) · [Checkpoint parts](research/unified-cog-history/UNIFIED-020/checkpoint-parts/MANIFEST.json) | Later binary custody does not establish a new independent replay |
| Shared scan numerical qualification | [PR #176](https://github.com/FPC-effortless/cdl-attention-experiment/pull/176) · [Pinned receipt](https://github.com/FPC-effortless/cdl-attention-experiment/blob/ed417d59338e223e6b1c2c6a7a051743f7421bbd/research/cog-structure-004/BLACKWELL_NUMERICAL_RECEIPT.json) | Recorded Blackwell deterministic AOT-eager pass; original T4 failure and Inductor limitations retained |
| Fresh-process native T4 isolation | [PR #180](https://github.com/FPC-effortless/cdl-attention-experiment/pull/180) | Measured T4 failure reproduced: 76 update comparisons and 2 predictions; first prefix rounding difference localized. Native qualification still fails |
| Authorized private recovery and newer studies | [Joint evidence index](https://github.com/FPC-effortless/woyengi-research-evidence/blob/main/JOINT_EVIDENCE_INDEX.json) · [Current custody status](https://github.com/FPC-effortless/woyengi-research-evidence/blob/main/00_CURRENT_STATUS.md) | Access-controlled; links do not authorize redistribution |

Before launching work, inspect current branch heads and later receipts, identify
active ownership, and verify the exact model/data/runtime/checkpoint chain.
CSM-CONDITIONAL-018 remains withdrawn. CSM-CONDITIONAL-019's failed overall
qualification remains a negative result. CSM-BOUNDARY-017 is not a recovered
copy of missing BOUNDARY-016. No artifact counts are training-fit counts.

The crosswalk preserves all 78 recovered-source hashes and all 145 published
017–019 source hashes from PR #65. Its unresolved fields are deliberately null
or explicit gaps; this change does not claim to close private dependency,
Lean compilation, missing-original, binary replay or current-head CI obligations.
The ten missing COG archive identities and fifteen historical DEPT identities
must not be summed until an artifact-level reconciliation establishes overlap.

Historical guides remain unchanged. Add new receipts with immutable revisions
and attach them to the existing joint index. Neither this navigation change nor
the Blackwell numerical pass authorizes full training, a merge or deployment.
