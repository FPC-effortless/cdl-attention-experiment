# Public-projection portability validation

Executed 10 December 2026 against the staged public archive at `research/cog-selection-thread-archive/`. This validation precedes GitHub publication; remote retrieval verification is a separate publication step. Original studies and the staged source were not modified. Python bytecode writing was disabled.

## Executed checks

All eight prepared commands completed successfully. The four suites passed their expected 76, 26, 136 and 99 software checks. These per-package counts do not represent trained models, independent scientific comparisons or new qualification evidence.

| Study | Test suite | Public replay |
|---|---:|---|
| COG-SELECTION-002 | 76 passed | Historical offline analysis completed |
| COG-SHADOW-002 | 26 passed | Four synthetic cases completed |
| COG-SHADOW-003 | 136 passed | Historical selector and domain checks completed |
| COG-SHADOW-004 | 99 passed | Historical continuation and synthetic worlds completed |

All 36 selected deterministic output files were byte-identical to their original counterparts: ten SELECTION scientific files plus their hash inventory, the SHADOW-002 four-case summary, ten SHADOW-003 selector outputs, and fourteen SHADOW-004 result/accounting files. Timing records and timestamp-dependent event digests are intentionally excluded from byte-identity claims.

The before/after guard verified that all 271 files in the staged study directories retained identical bytes. The run generated and hashed 95 fresh files outside the staged archive. Python was 3.12.16 with NumPy 2.3.5. Eight commands consumed 3.102 seconds of summed subprocess wall time; this excludes audit, publication and other session work and is not a whole-session cost measurement.

`EXECUTION.json` contains exact argument arrays, working directories, return codes, measured times, test counts, log digests and source/output hashes. `EQUIVALENCE_AND_LINKS.json` contains individual comparison digests and link findings. Eight raw command logs are retained.

## Archival navigation findings

All checked root-index and study-README local Markdown links resolve. The 63-link scan found 27 missing local-link occurrences, confined to two preserved historical documents:

- The admitted upstream `cog_selection_002/sources/cog-surrogate-001/REPORT.md` retains 11 links into the larger original upstream study. Those linked objects were not part of the ten-file admitted input subset. The complete upstream location is pinned in the archive.
- The unchanged standalone delivery `deliverables/COG_Selection_002_Report.md` retains 16 paths relative to its original study directory. The correctly located browsable copy is `cog_selection_002/REPORT.md`.

Preserve both historical documents byte-for-byte. Add the supplied `NAVIGATION_NOTE.md` beside the main index and link it from the handoff. This explains the correct viewing locations without rewriting original evidence. This scan checks local file targets, not external webpage availability or heading anchors.

## Scope

No neural training, GPU execution or protected evaluation occurred. Full SHADOW-003 preparation, which authenticates private campaign-context copies, was not run from the public projection; its publicly reproducible test suite and selector driver succeeded. Realized savings remain unmeasured and budget credit remains zero.
