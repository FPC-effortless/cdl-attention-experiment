# COG-SURROGATE-001 reconstruction — internal review

Date: 9 December 2026.

Disposition: no unresolved material issue found in the inspected source-admission, selector and adjudicator implementation for this pinned retrospective cohort. This is an internal implementation review. It is not an external replication of trained-model performance or a new demonstration of COG capability.

## Reconstruction boundary

The original analysis checkout, archive and unpublished commit were unavailable at the start of this reconstruction. The present importer, selector, adjudicator and tests are newly reconstructed code. They must not be identified as the original code or commit. The historical training sources and measurements, however, were recovered again from their original GitHub identities and authenticated against the hashes already recorded in the conversation.

The review distinguishes three evidence types:

| Evidence | Status |
|---|---|
| Original scientific source and measurement bytes | Recovered from GitHub and byte-authenticated |
| Original lost analysis implementation | Unavailable; reconstructed implementation has new code hashes |
| Prior reported numerical analysis | Comparison target for an independently executed reconstruction of the fixed policy; not new training data |

The reconstruction does not change the fixed model-selection policy to improve agreement with the earlier reported outcomes. No neural training, protected evaluation or architecture promotion occurred in this review.

## SEARCH-002 source custody

The scientific source is commit `5b164bc639fba66aeb450f45ab51dbd712ed88e5` in `FPC-effortless/cdl-attention-experiment`, directory `research/unified-search-002`. Eight recovered files match all eight previously recorded SHA256 values. Those source files establish the arm definitions, training budget, seed order and development metric computation.

The completion aggregate was recovered from artifact `15262596350` of workflow run `46134170029`. Its archive SHA256 is `cfb4fd005ffa6775d8bbafa3b641c622d3671181600e4cf35e9d0a1a9a33fc8e`; its `search-comparison.json` SHA256 is `0e4a9d699522e66b19d2773c367b0e1bab7896a9dbd802ac0fafefd015b30a1a`. Both exactly match the prior record.

Three SS_native_native raw artifacts were also freshly downloaded:

| Seed | Artifact ID | Archive SHA256 |
|---|---:|---|
| 9501 | 15260701133 | `42a0ddd0bbbe0235f7c647229b66b36ea4f82f06dd891a52009b2b789a646f46` |
| 9511 | 15259743105 | `7e5e0d5e3a2a64a3ef7a0801363c3da0a849efb6c291893df32f89633ca9deb8` |
| 9529 | 15260175121 | `7942c9021e3b9da30b4d7e9ceb8a5335d3afc98e7a16caf4c57ac1a479f4c452` |

Each archive digest matched the fresh GitHub artifact listing. The three checkpoint files, model safetensors and metrics were hashed as bytes against their recorded digests; model weights were never deserialized. Each of the twelve packaged small JSON files matched its exact archive member. Their hashes are pinned in `build_dataset.py` and recorded in [RECOVERY_INDEX.json](sources/search002/RECOVERY_INDEX.json).

The routine offline verifier authenticates the source and JSON buffers before parsing them and parses those same buffers. It does not rehash the omitted weight archives. Neither the recovery nor this offline analysis performs a forward pass or replays any of the 51 original checkpoints. The aggregate's upstream all-fit integrity checks remain distinct from the three freshly checked raw artifacts.

The importer and its tests were implemented by this reviewer. Their implementation is therefore not presented as an independent review of another author's importer. The selector and adjudicator were implemented separately and reviewed independently here.

## Data admission and grouping

The recovered aggregate contains 51 terminal rows: 17 configurations with seeds 9501, 9511 and 9529. The normalized table preserves all rows. The primary cohort contains 12 related COG configurations and 36 fit rows; the GQA configuration contributes three reference rows; four different training regimes contribute 12 separately excluded control rows.

Original execution identity is recorded only where directly supported by recovered raw receipts. The completion workflow reused earlier results, so assigning that workflow's run ID to every fit would be misleading. Synthetic analysis record IDs remain separate from execution metadata.

The source establishes that `eval4` and `eval8` take the middle development partition. Counterfactual replacements remain within that partition. Held query syntax therefore does not imply reserved-world TEST observations. The language evaluator uses internal development data from the official WikiText training split. Protected observations are not admitted as labels.

The five static features are allocated parameter count, slow-layer count, reflection-layer count, presence-bank flag and factor-address flag. All seeds of a configuration stay in one group. Final timings, trained-state properties, record identities and held-out outcomes are not predictors. The 220 held-out candidate pools overlap and do not supply 220 independent experiments.

## Numerical and policy review

The inspected selector correctly implements training-fold-only population standardization, centered ridge regression with fixed alpha 10, nearest-neighbor prediction with equal-distance ties averaged, deterministic candidate ties and exact uniform-random regret. The maximizing outcomes reverse the regret subtraction correctly. Held-out outcomes are used for adjudication after selection, not for scaling, fitting or choosing candidates.

The three constant zero paired/revision targets receive no discrimination or success summary. The smallest-parameter rule, nearest-neighbor rule and ridge are reported separately for each metric; no scalarized score hides their trade-offs.

The qualification audit requires a complete, unique three-seed group for every candidate and baseline, finite required outcomes and inclusive thresholds. It compares paired metrics directly with 0.9 and language loss directly with the same-seed reference plus 0.05. The direct comparison avoids introducing an artificial epsilon or rejecting the exact inclusive boundary through subtraction rounding.

The original protocol requires paired competence before independent confirmation and limits language regression before promotion. The audit identifies `NN_native_native` as its language-reference operationalization. All paired/revision outcomes are zero, so the zero-qualified-candidate result is already determined independently of the language reference. Passing the audit would still not authorize promotion.

The seed sensitivity analysis reuses frozen selections, using seed-specific oracles and random comparators. It is not new-seed transfer because the predictors' training labels already averaged these archived seed identities over other configurations. The result must retain the qualification that ridge loses to random on seed 9511 despite its favorable regret on configuration means.

## Frozen-choice authentication

The reconstructed selector receipt is pinned before parsing to SHA256:

`fbbe4724df8e2a4eb24e2b5cdfde5fadadbe75f9e51de47fedf14c0865cb7582`

The adjudicator also checks the canonical normalized input and its relationship to the selector's recorded input and code hashes. It therefore does not rely only on self-declared hash fields inside editable JSON.

An independent mutation check changed the selected ridge candidate to another valid member of its held-out pool while preserving the receipt's existing metadata. The frozen-choice loader rejected that altered receipt. Canonical production input was accepted; changed training budget, official TEST-access flag and valid-shaped foreign source hash were independently rejected.

## Checks actually run

- The reconstructed importer suite passed **21 tests**.
- The reviewer independently reran the separately implemented selector and adjudicator suites: **45 tests passed**.
- The explicit canonical-input and frozen-choice mutation checks described above passed.
- The source archives, source files and raw JSON members received the byte checks described above.

The coordinator's full-package validation record is authoritative for the combined suite and reproduction commands. Historical test counts from the lost implementation are not claimed as current tests of this reconstructed code.

## Scope limits retained

This review supports reproducibility and correctness of the bounded retrospective analysis. It does not establish adequate pretraining, convergence, broad cognitive competence, prospective compute savings, transfer to another campaign or the value of a deep neural surrogate. Historical attempts outside the completed SEARCH-002 aggregate are not treated as free acquisition data; complete all-attempt acquisition cost remains unknown. The separate Walsh timing diagnostic must retain its own data protocol and short-horizon interpretation.
