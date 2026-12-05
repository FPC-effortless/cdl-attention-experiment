# COG-CLARK-READER-001: Frozen-backbone open-answer transfer

**Decision: Do not use this readout for memory revision.** It fails to recover both answers on almost all changes. Fix evidence transfer and answer readout before comparing persistent update policies. Neither permanent memory writes nor hardware changes were authorized by this result. The test does not rule out trainable, end-to-end COG or establish competitiveness against a production Transformer.

## Evidence from published news
The [CLARK-News release](https://aclanthology.org/2025.findings-naacl.168/) contains published coverage and annotator-linked articles. Its questions are generated from Wikidata relations, not posed independently by humans. No synthetic conversations were included. On 1518 mapped open-answer observations spanning six dates, the fixed lexical ranker returned the same articles to COG-Liquid and a size-matched GRU. No multiple-choice answers, evidence labels, returned answer labels, or gold spans were fed to either at test time. The frozen backbones each saw 33,996,800 target tokens during their original training. COG-Liquid is a hybrid with sliding attention, not an attention-free architecture. Six identical-design span heads were trained on 3,072 [SQuAD 1.1](https://rajpurkar.github.io/SQuAD-explorer/) windows with article-disjoint 384-window validation; no head fit on CLARK.

Cells give raw correct counts for seeds **17 / 29 / 43**, not independent test sets. “Stale” means the previous canonical answer was emitted after a change, whether or not the reader got it right earlier.

| Frozen model and evidence choice | Both sides correct / 492 | Earlier answer correct / 492 | Updated answer correct / 492 | Stable snapshot correct / 529 | Stale outputs / 492 |
|---|---:|---:|---:|---:|---:|
| COG-Liquid, max_margin | 0/0/0 | 0/0/0 | 4/6/0 | 1/2/0 | 2/2/0 |
| GRU, max_margin | 0/0/0 | 1/2/2 | 0/3/1 | 0/6/1 | 1/2/2 |
| COG-Liquid, rank1 | 0/0/0 | 2/0/4 | 13/7/2 | 12/1/2 | 3/2/2 |
| GRU, rank1 | 0/0/2 | 5/7/6 | 5/5/5 | 7/7/6 | 4/5/1 |

The primary top-five max-margin COG-minus-GRU difference on complete changed pairs was **+0.000 percentage points**, with descriptive question-clustered interval **[+0.000, +0.000]** conditional on these three seeds. When neither reader succeeds, a degenerate interval is a floor effect, not evidence of architectural equivalence. Top-one is the prespecified aggregation sanity check. Top-five max-margin is over the score for the selected answer relative to the same passage's null score; not thresholded and not calibrated.

## What failed before memory could be tested
On the SQuAD validation positives both readers got exactly 67/1110 exact spans across the three seeds. These were answer-containing validation windows, selected using the same SQuAD supervision used to select the epoch; this is a diagnostic, not an independent benchmark.

- Gold-linked articles appeared on **both** sides in 454/492 transitions. The normalized canonical strings appeared on both sides in **162/492** across the full top-five articles and **69/492** in the selected 192-token windows. Article annotation is not a guarantee that the release's canonical answer can be copied verbatim. This is a label-side coverage diagnostic, not a model score or a test-time oracle.
- Among updated-answer snapshots, the string was present in a selected window in 170/492, yet the readers rarely extracted it. Both evidence packing and answer competence are barriers; neither can be diagnosed solely from article recall.
- Both dates were handled as independent reads. This is an answer-readiness test and does **not** demonstrate or refute persistent COG revision. Strong next control: a trained open-answer reader with the same chronological input and honest passage coverage, before introducing any persisted-state comparison. Exact benchmark matching and practical valid-alias or grounded generative evaluation should remain separate.
- No latency claim: batch/cache settings in this harness were selected for experiment throughput, not complete requests. No new backbone training, GPU use, or chip changes.

[Prior evidence intake](https://github.com/FPC-effortless/cdl-attention-experiment/blob/8260b2e64feef9bb0749fea6891f4b277af62ff2/research/cog-clark-intake-001/REPORT.md) · [Original checkpoint run](https://github.com/FPC-effortless/cdl-attention-experiment/actions/runs/46564856445) · [Replay](REPLAY.md)

## QA-trained reference (secondary)
After the primary runs were launched, a public [deepset/minilm-uncased-squad2 checkpoint](https://huggingface.co/deepset/minilm-uncased-squad2/tree/934656cdda79824eabf503ed56e15c01ddbdbe3f) was added as an unmatched competence control, not as an architecture or efficiency comparison. It has 33,212,930 parameters, materially larger than the 1.7M backbones, with much more task-specific training. It received the identical selected passage text and no labels; its own tokenizer and span scorer were used. Top-five max-margin: **3/492** complete changed pairs; **39/492** updated answers, **41/529** stable answers, and **46** stale outputs. Top-one: **7/492** complete changed pairs and **50/492** updated answers. The difference distinguishes readout competence from source availability; it does not establish gains from persisted state, COG's attainable limit, or the speed of either model.
