# LRC-CAMPAIGN-001 — first executed tranche, 2026-12-11

This is a partial execution of the requested program. No new neural training ran. The completed work is a frozen-model inference optimization and full-development-corpus lexical retrieval experiment. Authentic-text LRC/MemNet answer training, supervision/curriculum ablations, growing learned indexes and directional-conflict integration remain unexecuted.

## Frozen trained LRC vs MemNet

All three published checkpoint seeds (901,902,903) achieved 100% answer accuracy and both-support retrieval on 10,000 IID and 10,000 withheld-pair worlds per seed. Optimized LRC gold-candidate coverage was 100%. These are 20,000 newly generated inputs reused across checkpoints (60,000 checkpoint-world evaluations), not 60,000 independent examples. Worlds within a quartet are counterfactually related. These are familiar finite-vocabulary synthetic templates, not real language or new-entity generalization. Generation seeds and data hashes are retained; no claim of exhaustive historical train/test disjointness.

Final vectorized preparation and reader matched original selected supports and logits exactly across all 60,000 evaluations. Twelve additional panels checked ordinary, reordered, over-capacity and tied-memory cases across the three seeds. Those checks qualify implementation semantics, not learned capability. At most two buckets and four candidate slots per hop are considered; codebook ranking separately scores 16 codes. No unbounded fine-key scan was substituted.

## Isolated timing

Intel Xeon Platinum 8573C, PyTorch 2.15.0 CPU, one Torch thread, float32, 16 records, two dependent reads, one four-class answer. Timings are milliseconds per batch, medians across the three per-checkpoint medians. Each condition has 20 warmups and 101 interleaved measurements. Full calls include neural record encoding and index preparation but exclude raw-text tokenization and weight loading. Prepared calls reuse memory; MemNet caches both hop projections. No competing experiment was running for this timing run. Host scheduling and shared-cloud variability remain possible; no deployment or GPU speed claim.

| Batch | Original LRC full | Optimized LRC full | MemNet full | Optimized LRC prepared | MemNet prepared |
|---:|---:|---:|---:|---:|---:|
|1|0.6597|0.7572|0.2822|0.4679|0.1655|
|8|2.6202|1.0548|0.4757|0.5528|0.2258|
|32|9.1201|1.6987|1.1443|0.6808|0.3181|
|128|32.6878|3.8048|4.3077|1.0426|0.7433|

At batch 128 the optimized complete call is 8.59x faster than original LRC and 1.13x faster than MemNet in this run. Prepared LRC still loses to prepared MemNet. At batch 1 optimized LRC is 14.8% slower than original LRC and 2.68x slower than MemNet. Thus the vectorized implementation should not replace the small-batch default unconditionally. This is an inference-only engineering intervention; no training time or new 12:1 composite score is claimed.

## Full SQuAD v1.1 retrieval control

Fit word/bigram TF-IDF vocabulary and IDF on 92,150 training-context sentences; evaluate all 10,570 development questions against the original paragraph plus deterministic randomly sampled distractor sentences from the development corpus. No QA labels enter fitting or ranking. Gold labels are derived from supplied answer spans for scoring. 70 questions have no answer wholly contained in a split sentence and remain counted as failures. Corpus hashes are in real_coverage.json. Five panels yield 52,850 query-panel evaluations, correlated because questions repeat.

| Candidate sentences | Top-1 answer-sentence retrieval | Top-4 coverage | Top-16 coverage |
|---:|---:|---:|---:|
|16|74.87%|94.62%|99.34%|
|64|72.29%|91.58%|96.50%|
|256|66.99%|86.99%|93.97%|
|1024|59.35%|78.74%|89.82%|
|4096|49.91%|67.79%|80.90%|

The nominal 16 panel retains full original paragraphs and reaches 28 sentences for some questions. Top-k coverage is measured AFTER scoring all sentences, so it is not evidence of bounded retrieval. This is a lexical baseline, not trained LRC, MemNet, multihop reasoning, or answer EM/F1. The exploratory development set has been used in earlier research; it is not a sealed final test. Its timing ran partly alongside the first frozen-model pass and is not used for comparative speed claims.

## Reproduction and outstanding work

See README.md, final source, raw JSON and SHA256SUMS. frozen_v1.py and frozen.json preserve the earlier loop-based-preparation experiment; use parity_final.json, qualification.json and timing_isolated.json for the final implementation. All original weights remain unchanged. No merge or deployment.

The full requested campaign remains incomplete. Further work needs a documented authentic-text adaptation and matched training recipe (the original 29-word/four-answer model cannot directly consume SQuAD), article-disjoint development selection, learning curves and convergence checks before qualification, plus genuine multihop and conflict datasets. Merely multiplying the old synthetic cases would not complete that work. No background training job is claimed to be running.
