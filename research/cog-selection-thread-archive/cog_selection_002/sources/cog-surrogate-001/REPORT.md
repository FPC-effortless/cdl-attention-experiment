# COG-SURROGATE-001: reconstructed results and decision

Date: 9 December 2026. Status: reconstructed retrospective development analysis; no architecture promotion.

## Decision

The recovered evidence supports retaining inexpensive selection rules as baselines. It does not yet justify a deep neural surrogate for COG experiment selection or establish reduced end-to-end training cost.

Fixed ridge regression reduces average language-selection regret from **0.012174 to 0.004091 BPB** within twelve related historical COG configurations. The improvement is uneven across seeds, and **zero of twelve** primary configurations meets the original paired-memory and revision requirements. A separate timing pilot supports a simple prefix-loss rule at its short 60-second endpoint. These are bounded retrospective findings, not adequately trained capability or prospective savings claims. [1,2,3]

## What was reconstructed

The earlier local package was not published and its temporary files were lost. The user had not downloaded the archive. We recovered original experimental sources and measurements from their exact GitHub commits and artifact identities, rebuilt the analysis, and executed new tests. This package has new code and output hashes. It is not the lost commit `2a318d0a18c691cf87469c97d939c4d6582dd960`.

The fixed policy and earlier numerical summaries survived in the conversation. The reconstruction preserves that policy, computes outcomes from the recovered data, and compares them afterward with an explicitly labeled transcription. The reference transcription is not an input to fitting or selection. Its agreement report is [reconstruction_comparison.json](evidence/reconstruction_comparison.json). Matching numerical summaries is not byte-identical recovery of the original implementation. Historical results were already known, so neither study is prospective preregistration. [4]

The motivating DELSSOME principle is to separate inexpensive candidate selection from verification using the original expensive computation. The paper's speedup factors are not transferred to COG. This study asks only whether existing development evidence can support useful selection before investing in a more complex surrogate. [5]

## Evidence and scientific scope

| Cohort | Records | Role |
|---|---:|---|
| SEARCH-002 primary COG factorial | 12 configurations × 3 seeds = 36 fits | Pre-run selection |
| SEARCH-002 GQA | One configuration × 3 seeds = 3 fits | Reference only |
| SEARCH-002 mixed-oracle/fixed-world controls | Four configurations × 3 seeds = 12 fits | Retained but excluded from the primary analysis |
| Walsh 002 equal-time panel | Five arms × 3 seeds = 15 fits | Separate continuation diagnostic |
| Walsh 002 matched-exposure panel | 36 fits paused at 64/3,072 updates | Incomplete; excluded from terminal-outcome fitting |

SEARCH-002 crosses NN/SS/BB temporal patterns with native/presence banks and native/factor addressing. NN adds no slow/reflection pathway, SS adds two slow pathways, and BB adds two slow and two reflection pathways. These are related factorial configurations from one campaign, not twelve independent architecture families. GQA supplies one reference configuration and cannot support modeling variation within the attention family. Different training regimes are not pooled. [6]

Each declared SEARCH-002 fit completed 1,024 updates, 12,582,912 real-byte targets, 8,192 four-key examples and 8,192 eight-key examples, with approximately 1.077 million parameters. Language evaluation uses 5,029,184 internal development targets from a document-contained partition of official WikiText-103 training data, context 768 and an unrestricted 288-symbol vocabulary. Completion of this screening budget does not establish adequate pretraining or convergence. [6,7]

Cognitive outcomes use development worlds. Held syntax is held query syntax within those development worlds, not the reserved world partition. Only six approved development outcomes are extracted. SEARCH-002 official validation/TEST and reserved-world records are not admitted. Walsh uses a separate official validation endpoint under its own protocol; its outcomes are not numerically pooled with SEARCH-002. [6,8]

### Evidence custody

The recovered SEARCH-002 aggregate and eight scientific source files match their previously recorded SHA256 values. Three SS_native_native artifacts were recovered independently of the aggregate; all twelve small JSON members are pinned and cross-checked. Recovery also hashed checkpoint/model bytes without loading or executing weights. Those large files are omitted from this package, and routine offline analysis does not repeat their byte checks. No fresh replay of all 51 checkpoints is claimed. [7]

The completion workflow reused some older fits. Normalized analysis-record IDs do not imply that every fit originally ran in that workflow. Original execution origins remain unknown except where established by the three recovered receipts.

The exact Walsh timing receipt is authenticated before parsing and checked for complete cohort, source/recipe identity, full validation coverage, actual time-budget crossings and TEST-access flags. The separate incomplete panel is authenticated but not admitted to terminal analysis. [8]

## Pre-run selection results

Selectors use five static features: allocated parameter count, slow-layer count, reflection-layer count, presence-bank flag and factor-address flag. Losses, timings, trained-state properties, seed IDs and record IDs are not predictors.

Three seed outcomes are averaged per configuration. Every three-configuration candidate pool is held out, leaving nine training configurations. All seeds remain together, and feature scaling uses training-fold means and population standard deviations only. The fixed methods are ridge with alpha 10 and an unpenalized intercept, one nearest neighbor with equal-distance ties averaged, smallest parameter count and exact uniform-random choice. No hyperparameters are tuned. IDs resolve selection ties deterministically. [1]

Regret compares a selected candidate with the best observed candidate in the same held-out pool. For losses, regret is selected loss minus pool minimum; for scores, it is pool maximum minus selected score. Held-out labels adjudicate already made choices and do not affect fitting or selection.

| Method | Language regret, BPB | Eight-key long-context regret, fraction | Reset regret, fraction |
|---|---:|---:|---:|
| Ridge | **0.004091** | 0.052853 | 0.189820 |
| Nearest neighbor | 0.007164 | 0.047532 | 0.286500 |
| Smallest parameter count | 0.019809 | **0.033896** | **0.166104** |
| Exact uniform random | 0.012174 | 0.061886 | 0.196072 |

Ridge reduces language-selection regret by **66.4% relative to random**, an absolute **0.008083 BPB** improvement in average selected outcome. Average selected language BPB is 2.062355 for ridge, 2.065429 for nearest neighbor, 2.078073 for the parameter rule and 2.070439 for random. The average pool-specific hindsight optimum is 2.058265 BPB. The 66.4% figure is a reduction in selection regret, not a reduction in language-model loss or training cost. [1]

There is no uniform advantage across objectives. The parameter rule has lower regret on the two nonconstant cognitive diagnostics, while nearest neighbor performs worse than random on reset. No scalarized score was introduced to conceal those differences. The full outputs retain every prediction, choice and observed outcome.

### Qualification and constant outcomes

The original protocol requires each seed to achieve at least 0.9 on four-key paired correctness, eight-key paired correctness and revision paired correctness before independent confirmation. It separately requires no more than 0.05 BPB regression against a matched native control before promotion, together with later confirmation requirements. This audit explicitly operationalizes the language reference as same-seed `NN_native_native` and applies inclusive comparisons without an added tolerance. [6]

All three paired/revision outcomes are exactly zero for every primary configuration and seed. Therefore **0/12 primary configurations pass**, or **0/13 including GQA**. The paired failures determine the verdict independently of the language-reference choice. Passing this audit would still not authorize promotion. [2]

Constant targets provide no discrimination. A predictor that always says zero would produce zero regret while identifying no competent model. The pipeline marks these targets as constant and omits misleading success summaries. The evidence does not show which configuration will acquire the required competence after adequate training; failure at this short historical endpoint does not settle that question.

### Seed sensitivity

The posthoc seed audit retains the mean-trained choices unchanged and compares them with each seed-specific oracle and exact random comparator:

| Seed | Ridge regret, BPB | Random regret, BPB |
|---|---:|---:|
| 9501 | 0.003776 | 0.023492 |
| 9511 | 0.005952 | 0.004022 |
| 9529 | 0.014126 | 0.020589 |

Ridge loses against random on seed 9511. All three fixed selectors also lose to random on all three variable outcomes for that seed. The favorable mean-language result is therefore uneven. This is not new-seed transfer: training labels already average those archived seed identities across the other configurations. Mean seed-specific regret and regret on mean outcomes differ because averaging and taking the pool optimum do not commute. [2]

The 220 held-out pools overlap. They are not independent samples and do not justify naive fold-based confidence intervals or significance tests. Only twelve related configurations provide configuration variation.

## Separate continuation diagnostic

Walsh 002 has five arms—native, Walsh, band, dense-small and A0 transformer—and seeds 17, 29 and 43. Each completed its declared 60-second nominal training horizon. Prefix observations at 15 and 30 seconds belong to those same schedules; they are not separately optimized short runs or additional independent fits. [8]

The rule ranks all arms by prefix development loss, retains one or two and then adjudicates their recorded 60-second outcomes. The choice function sees no endpoint labels. Exact random comparison enumerates every unordered shortlist of the same size.

| Prefix | Retained | Seeds retaining endpoint winner | Mean regret, BPB | Random regret, BPB |
|---|---:|---:|---:|---:|
| 15 seconds | 1 | 3/3 | 0 | 1.026481 |
| 15 seconds | 2 | 3/3 | 0 | 0.705059 |
| 30 seconds | 1 | 3/3 | 0 | 1.026481 |
| 30 seconds | 2 | 3/3 | 0 | 0.705059 |

Top one selects A0 for every seed; top two retains A0 plus native. A0 is the endpoint winner. Endpoint losses vary substantially across arms, so the zero regret here is not a constant-target artifact. This observation required no learned surrogate and supports testing the simple rule prospectively. It does not establish reliability at an adequately trained horizon or across new campaigns. [3]

### Cost accounting

Every candidate pays its prefix. For prefix p and retained count k, nominal training-only cost is `5*p + k*(60-p)`, versus 300 seconds for five completed arms. At 15 seconds, keeping one gives 120 seconds (60% nominal reduction), while keeping two gives 165 seconds (45%). At 30 seconds, the schedules are 180 and 210 seconds (40% and 30%).

These are counterfactual calculations. All historical arms already completed, so this study saved no historical training compute. Actual validation, setup, step-boundary overshoots, checkpointing, persistence, scheduling and export are excluded from those formulas.

The archived complete panel records 901.141 training-seconds, 60.627 evaluation-seconds and 996.542 local-fit wall-seconds. Local wall time itself excludes some external persistence, idle time, bootstrap, replay and export costs. End-to-end savings remain unknown. SEARCH-002 complete all-attempt acquisition cost is also unavailable, and heterogeneous historical CPU times are not used to rank architecture efficiency. [3]

## Next scientific decision

Retain ridge and observed prefix loss as inexpensive baselines. Obtain adequately budgeted endpoints that distinguish competent from incompetent candidates, then freeze a selection policy before testing new configurations or campaign blocks. A deep surrogate should demonstrate added value over random, fixed rules and simple regression on those new cases.

The relevant comparison is verified joint quality at equal complete resource cost, or a predeclared noninferiority margin with a lower complete cost. Count evidence generation, selector fitting, every paid prefix, failed attempts, validation and final confirmation. A retrospective ranking improvement alone does not establish this tradeoff.

## Verification

Fresh validation passed **87 tests**. Eight new scientific outputs reproduced byte for byte in a separate directory. All **44** scalar comparisons with earlier reported summaries agree exactly, with maximum absolute difference **zero**. These checks verify the reconstructed package; they do not establish original implementation byte identity. The executed record is [validation.json](evidence/validation.json). [REVIEW.md](REVIEW.md) documents independent internal implementation review. Neither constitutes external replication or a new neural-model experiment. Delivered-file hashes are listed in `SHA256SUMS`, and README reproduction commands preserve delivered evidence while writing fresh outputs elsewhere.

## References and evidence

1. [New selector outputs](evidence/selector_results.json), [normalized records](evidence/normalized.json), [summary CSV](evidence/selection_summary.csv).
2. [New original-condition and seed audit](evidence/adjudication.json).
3. [New continuation results and cost accounting](evidence/continuation_results.json).
4. [Reconstruction record](RECONSTRUCTION.md), [prior conversation transcription](prior_reported_results.json), [numerical comparison](evidence/reconstruction_comparison.json).
5. Zeng, Tian, Zhang et al., *Optimizing biophysical large-scale brain circuit models with deep neural networks*, Nature Methods (2026), [article](https://www.nature.com/articles/s41592-026-03292-7). The supplied article motivates selection/verification separation; no reported speedup is imported into this study.
6. SEARCH-002 [original scientific protocol](https://github.com/FPC-effortless/cdl-attention-experiment/blob/5b164bc639fba66aeb450f45ab51dbd712ed88e5/research/unified-search-002/PROTOCOL.md), [PR #119](https://github.com/FPC-effortless/cdl-attention-experiment/pull/119), [packaged protocol](sources/search002/PROTOCOL.md).
7. SEARCH-002 [completion workflow](https://github.com/FPC-effortless/cdl-attention-experiment/actions/runs/46134170029), [recovery index](sources/search002/RECOVERY_INDEX.json), [source verification](evidence/ingestion_verification.json). Aggregate SHA256 `0e4a9d699522e66b19d2773c367b0e1bab7896a9dbd802ac0fafefd015b30a1a`.
8. Walsh 002 [PR #169](https://github.com/FPC-effortless/cdl-attention-experiment/pull/169), [exact timing receipt](https://github.com/FPC-effortless/cdl-attention-experiment/blob/479c4f5a46399a7bbc02505a9806755326b63b4c/research/cog-mirage-walsh-002/evidence/gpu_equal_time.json), [recovery manifest](sources/walsh002/RECOVERY_MANIFEST.json). Receipt SHA256 `aad46aa9a1c6fba06e74f7b4e560c9b9e496a0def4fa44bab1263fed7c920699`.
