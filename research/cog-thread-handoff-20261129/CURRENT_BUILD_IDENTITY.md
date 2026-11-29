# Current standard and thinking COG: identity unresolved

As of 29 November 2026, the available research handoff does not establish the exact current standard/thinking model pair. Historical implementation recovery is not current-release identification.

## Evidence checked

- `WOYENGI_CURRENT_COG_INTAKE_AND_DILIGENCE.zip`, Library ID `libfile_fde3_f-6f9b77e62c60819196bf3e57c61e3d2c_d6ad6c4f86c88191a55fed20a976a353`, version 0: read `SOURCE_REGISTER.md`, `VERSION_GATE.md` and the intake documentation. SOURCE_REGISTER explicitly states that two canonical standard/latent language releases with source, complete checkpoint and data receipts have not been identified.
- GitHub releases listing for FPC-effortless/cdl-attention-experiment returned the historical LRC-ROUTE-REPAIR-002 prerelease, not a current COG pair.
- Listed 239 branch names and searched default-branch code in cdl-attention-experiment and veritas for thinking/checkpoint references. No explicit current-pair identity was recovered from these checks. Branch-name inspection is not exhaustive examination of every branch's files.
- Inspected the available research source snapshot. It supplies experimental lineages, not a canonical release selection.

## Required exact identity, separately for each arm

1. Explicit canonical model/release name and the record designating it as the intended current arm.
2. Immutable source commit and complete model/runtime/configuration dependencies.
3. Full checkpoint location and SHA-256; if a delta, every parent checkpoint and loading order.
4. Tokenizer/vocabulary/configuration hashes and executable inference entry point.
5. Training-run ID/receipt tying that exact source/configuration to the weights, including exposure and initialization lineage.
6. For the thinking arm: the loop implementation, enabled runtime configuration, actual step logging and same-weight one-step versus normal-loop controls.

A source branch alone does not identify trained weights. A checkpoint alone does not establish the source that produced it. A task-specific module does not automatically identify an integrated language model.

## Classification retained

| Family | Use pending explicit current-release binding |
| --- | --- |
| REPAIR-009 Native HH / Unified U | Historical whole-language parents; do not silently designate current standard/thinking arms |
| COG-035 | Byte-revision research reference |
| COG-038/039 | Symbolic retrieval and equal-exposure controls |
| COG-040 | Six older retrieval continuations; Kaggle v3/v4 are duplicate campaigns |
| COG-LR experiments | Latent-mechanism and task-specific controls, with supplied structure/search boundaries retained |
| TinyStories MATCHED-002/FULL-003 | Historical REPAIR-009-derived transplants, not verified current models |

Do not infer that current standard means HH or that current thinking means U. Do not infer that a newer experiment number is an integrated successor. No newer current build was invalidated or benchmarked by this identity lookup.

## Benchmark state

The current-standard/current-thinking matched comparison remains unbound until the two intended source/checkpoint pairs are identified. Historical controls can be reproduced under their own names. If a new integrated model is built, give it a new release/run identity rather than retroactively relabeling an old checkpoint. This is a provenance prerequisite, not a new permission request or a claim that a current model is scientifically defective.
