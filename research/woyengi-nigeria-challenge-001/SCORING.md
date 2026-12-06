# Local scoring starter

This dependency-free Python 3 program compares two already-produced prediction files against the same reference dataset. It does not download data, call an API, run a model, train, or establish any Woyengi competitor result. Its tests use tiny synthetic fixtures solely to verify scoring behavior.

## Input contract

Provide UTF-8 JSONL files, with one JSON object per line and no blank records. Dataset rows require:

| Field | Type and meaning |
| --- | --- |
| `id` | Unique nonempty string, matched exactly across files |
| `language` | Nonempty language or language-pair label, used exactly as supplied |
| `session_id` | Nonempty identifier for a whole independent evaluation cluster |
| `task` | `text_exact` or `asr` |
| `reference` | String; an empty or whitespace-only ASR reference means silence |
| `required_entities` | Optional list of nonempty strings; accepted as metadata, **not scored** |

Each prediction row requires the exact dataset `id` and a string `prediction`. Empty predictions are valid predictions. Missing, extra, or duplicate IDs, duplicate JSON keys, empty files, invalid field types, unsupported tasks, and inconsistent cluster identities fail evaluation. Both prediction files must cover the entire dataset even if it contains several tasks. Dataset record order and prediction record order need not match.

Every session must belong to exactly one language and one task. If the same speaker contributes multiple dependent sessions, use a speaker-level cluster ID where it remains consistent with that requirement, or extend the protocol before analysis. Do not split one dependent session into several artificial independent IDs. This starter does not model cross-language dependence, hierarchical speaker/session effects, or crossed speaker and prompt effects.

## Reproduce

Run from this directory:

```bash
python3 -m unittest -v test_scoring.py
python3 score_predictions.py --dataset dataset.jsonl --baseline baseline.jsonl --candidate candidate.jsonl --bootstrap-reps 2000 --seed 20261206 --output comparison.json
```

The command fails before producing a new report if input validation fails and refuses an output path that resolves to any input file. Choose a new output path per run: a pre-existing output file is not deleted on failure. Record the dataset and prediction file hashes, model revisions, decoding settings, timing protocol, hardware, and scorer version in the surrounding experiment manifest. The report itself identifies the normalizer, bootstrap seed, and schema.

## What is measured

### Canonical text answers

`nfc_whitespace_v1` applies Unicode NFC, collapses Unicode whitespace to a single space, and trims surrounding whitespace. It preserves case, punctuation and diacritics. Thus composed and combining forms of the same accented character match, but removing a tonal mark does not. `canonical_answer_exact_match` is the fraction of normalized strings identical to the reference.

Use this only for tasks with a canonical structured answer. A paraphrase may be correct and fail exact matching. This is not a semantic chat, translation quality, helpfulness, or cultural-competence score. It cannot establish general language-model superiority.

### Speech recognition

`nfc_casefold_nfc_whitespace_tokens_v1` applies NFC, Unicode case folding, NFC again, then whitespace normalization and tokenization. Diacritics and punctuation are preserved. `word_errors` is token-level Levenshtein distance, including insertions, deletions and substitutions. `corpus_wer = total_word_errors / total_reference_words` across **non-silent** examples, and may exceed 1.0. The score is a fraction, not a percentage.

`macro_language_wer` is the unweighted mean of defined per-language corpus WERs. It excludes languages with no reference words and reports how many languages are eligible. Corpus WER gives more influence to languages with more reference words; macro WER gives each eligible language equal influence.

Silence rows are excluded from WER and evaluated separately: `silence_hallucination_rate` is the fraction of silence rows with nonempty normalized output. An all-silence subset has `corpus_wer: null`, never zero. A subset without silence has `silence_hallucination_rate: null`. `utterance_exact_match` includes all utterances, including correctly empty silence outputs. It is transcript exactness, not downstream task success.

**Some external scorers include silence insertions in pooled WER or remove punctuation and diacritics. Published vendor WERs are not directly comparable without matching their data, normalization, segmentation and silence treatment.** Do not infer a competitive improvement from comparing those published numbers with this starter's output.

### Paired uncertainty

Every comparison is candidate minus baseline. Positive exact-match differences favor the candidate; negative WER differences favor the candidate. A delta of `0.10` means 10 percentage points, not 10% relative improvement.

Bootstrap draws sample whole sessions with replacement within each language/task stratum, keeping the number of clusters per stratum fixed. Each selected session contributes all its rows to both models. Overall task-level and per-language reports give paired exact-match differences and, for ASR, paired corpus-WER differences, with percentile 95% confidence intervals. There is no pooled mixed-task leaderboard score. WER intervals apply to corpus WER, not macro-language WER. Silence hallucination rates have no bootstrap interval in this starter.

Clusters with different numbers of examples can change the row count in a resample. Exact-match estimates remain weighted by examples; WER remains weighted by reference words. If any bootstrap replicate has no reference words, the WER confidence interval is `null` and undefined replicate counts are reported rather than silently conditioning on defined draws. The observed WER difference can still be defined.

Intervals are flagged if any stratum has fewer than two clusters. A degenerate interval, including `[0, 0]`, can arise from identical paired behavior or insufficient variation; it is not proof of certainty or generalization. These intervals do not correct for many comparisons, data contamination, reference errors, or benchmark selection. Predeclare the primary task/language outcome and use a protected holdout before making an experimental claim.

## Deliberately omitted

Entity substring scoring is omitted because occurrence does not demonstrate that a model associated a name, amount or identifier correctly. This program makes no inference about numeric understanding, semantic correctness, speech naturalness, clinical validity, deployment quality or energy use. Those require separate validated measures and evidence.
