# NEXUS-UTILITY-003: filtering authentic revisions before a write

**Decision: do not use this learned filter as a Nexus write gate.** Authentic factual-change classification was learnable, but no evaluated confidence cutoff reached 99% precision with even 50 development writes. Do not spend GPU time widening these edit-only scorers. Keep abstention/no automatic write as the default until a source-aware policy passes a prospective qualification.

## Evidence
Prior [Nexus predictive compression](https://github.com/FPC-effortless/cdl-attention-experiment/blob/a15be2741dc422f7df8b6c7843bf6cfccde37ca7/research/nexus-info-002/REPORT.md) used bytes, not semantics. The separately supplied NEXUS-RELIABILITY-002 transcript GRU package showed negligible benefit from preserving its associative state. [COG PR #73](https://github.com/FPC-effortless/cdl-attention-experiment/pull/73) already compared provisional reads and verified writes on MultiWOZ; this experiment does not rerun it.

Using the authors' separately published [VitaminC revision-flagging task](https://github.com/TalSchuster/VitaminC#revision-flagging) ([paper](https://aclanthology.org/2021.naacl-main.52/)), fit two single-thread CPU logistic scorers from raw before/after snippets and training labels. No constructed edits, title, revision metadata, annotated diff or label goes into inference. The program computes its own token diff. Official splits filtered before fitting contain 234,204 train, 36,107 dev and **30,591 test edits across 4,195 held-out pages**. Test has 11,169 factual changes and 19,422 labeled nonfactual. The custody check detected 75 revision IDs and 265 normalized text pairs repeated across official splits; all associated cases were removed from all splits (1,313 removals after dropping empty/missing pairs, before any fit). No overlap in retained IDs, pages, or normalized pairs. The full split/exclusion manifest is in `dev_lock.json`.

| Policy | Edit-change precision | Factual-change recall | Nonfactual suppression | Average precision | CPU p50 |
|---|---:|---:|---:|---:|---:|
| Always write | 36.51% | 100% | 0% | 36.51% | trivial |
| Never write | no writes | 0% | 100% | 36.51% | trivial |
| Changed numbers | 64.31% | 48.36% | 84.56% | 49.95% | 49.7 us |
| Changed text fraction | 43.62% | 87.88% | 34.68% | 53.66% | 48.8 us |
| Compact learned edit features | 58.87% | 74.66% | 70.01% | 65.05% | 53.6 us |
| Hashed learned edit terms | 60.91% | 75.49% | 72.13% | 71.61% | 193.5 us |

The table uses development-locked F1 fallback for continuous scorers (no qualifying threshold); the number rule is fixed. Numeric-rule precision is higher at its lower-recall operating point, not evidence that its ranking is superior. The lexical fallback would admit **5,412 nonfactual edits** while identifying 8,432 factual edits. A separate raw-score replay reproduced all 24 test confusion counts. No current result authorizes automatic writes. Development-locked policy thresholds were applied once to test; no independent corpus replication was performed.

CPU latency is single-item preprocessing plus reference score on 1,000 sampled official test edits, excluding I/O, thresholding and all memory service calls. The shared tokenizer/diff path computes unused features for simple policies; these are reference timings, not optimal limits. Scorer numeric arrays + threshold occupy 400 B compact and 524,304 B lexical; excludes Python objects, preprocessing buffers, executable code and persistence. Neither scorer trains or modifies COG itself.

## What this says about Nexus and W-SPU
A text edit can change a fact without establishing that the new assertion is accurate, properly sourced, or addressed to the correct entity. Conversely, a factual update may have small lexical distance. This benchmark establishes neither real memory retention utility nor correctness of a complete correction. Keep the memory store separate from the eligibility decision. Do not design a dedicated confidence unit around these scorers. The source-aware next step requires independently labeled evidence, target identity, and before/after downstream query correctness on full revision streams or a fresh naturally logged dialogue series. Replay the real COG and the strongest verified/provisional policy under identical budgets. Expose no gold addresses or boundaries at inference, and record wrong-recipient writes, stale answers, non-target changes, rare supported corrections and complete latency.
