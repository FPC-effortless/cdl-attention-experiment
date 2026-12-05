# COG-REAL-FACTUALITY-001

A controlled real-text comparison on [Waterloo's UDS-IH2 event factuality release](https://huggingface.co/datasets/compling/event_factuality), based on [Decomp factuality annotations](https://decomp.io/projects/factuality/) and English Web Treebank. No synthetic cases. Six matched neural fits, three seeds per arm. Pre-training exact text de-duplication across splits removed 40 train and 7 dev rows and retained all test rows: 20,318 train, 2,432 dev, and 2,359 held-out test event predicates. Independent alignment matched every test event to its token in the original Treebank. Restricted to classifying indicated predicates; does not qualify full COG or justify automatic memory writes.

| Model | Balanced accuracy | Macro F1 | All events correct in mixed sentences | Non-factual events labeled factual |
|---|---:|---:|---:|---:|
| Majority | 50.00% | 38.68% | 0.0/237 | 871.0/871 |
| Target lemma | 58.09% | 57.62% | 46.0/237 | 599.0/871 |
| Linear word and phrase | 78.73% | 79.56% | 99.0/237 | 281.0/871 |
| COG-style local mixer | 79.78% | 79.98% | 127.3/237 | 233.0/871 |
| Matched full-attention mixer | 75.55% | 75.47% | 68.3/237 | 264.0/871 |

For neural arms, table entries are means across seeds. Balanced accuracy averages recall of the two classes. The mixed subset is 237 original sentences containing both annotated labels. A sentence passes only when every labeled event is correct. Counts are averaged on the same sentences, not pooled as independent observations. The false-confirmation column counts classifier errors, not observed memory writes.

Local minus matched attention: +4.23 percentage points balanced accuracy; paired sentence-bootstrap interval [+2.62, +5.79] with seeds averaged before resampling. Local strict mixed counts by seed: [131, 118, 133]; matched attention: [73, 71, 61]; local false confirmations: [237, 205, 257]; matched attention: [259, 253, 280]. Neither neural arm was pretrained. No inference performance claim was tested. Report training wall-clock separately from inference.

## Decision
Do not ship either classifier as a memory-write rule. Keep architecture research on human-annotated, naturally occurring documents. The next end-to-end qualification must ingest raw documents without supplied entity addresses or predicate locations, score wrong or collateral writes, compare a strong pretrained baseline and report throughput and memory at matched quality.

See REPLAY.md for sources, hashes and commands and SUMMARY.json for all aggregate results. The private handoff also includes per-predicate predictions and complete logs.
