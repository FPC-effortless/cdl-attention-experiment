# COG-CLARK-PACKING-002: Passage selection with one frozen question-answer reader

**Decision:** Keep the original overlap window as the control. The tested passage changes did not demonstrate a robust gain in complete before/after answers. Do not promote a passage policy or enable persistent writes from this run.

[CLARK-News](https://aclanthology.org/2025.findings-naacl.168/) provides dated published articles and Wikidata-derived questions. This replay uses the same 1,518 mapped snapshots and 492 paired changes as [reader qualification](https://github.com/FPC-effortless/cdl-attention-experiment/blob/3925e84790bec2b30073a1e3a6947ab82e0fe04c/research/cog-clark-reader-001/REPORT.md). The questions are templated, not independently authored; no synthetic article or test fixture is counted as evidence.

The top-ranked eligible article, reader weights, and one reader call per snapshot are fixed. The three policies spend approximately the same source-token budget (192 combined COG-token positions, allowing up to four positions of decoded-piece retokenization drift). The reader uses its own tokenizer, so exact effective input lengths are recorded separately. Policies are: baseline contiguous overlap; rare query terms plus sentence co-occurrence, contiguous; and two non-overlapping rare-term excerpts in source order, with cross-gap answers disallowed. Ranking and window selection do not use provided answers or evidence links. IDF only sees articles eligible at the snapshot date. No learned weights were updated.

| Passage strategy | Both canonical strings visible / 492 | Both answers correct / 492 | New answer correct / 492 | Stable answer correct / 529 | Stale answer after change / 492 | Mean reader input tokens |
|---|---:|---:|---:|---:|---:|---:|
| overlap | 37 | 7 | 50 | 55 | 34 | 102.4 |
| idf | 37 | 5 | 47 | 51 | 34 | 101.9 |
| two_excerpts | 30 | 4 | 45 | 57 | 33 | 97.8 |

All three use the same article; both annotated articles were selected in **243/492** transitions. Literal coverage is a normalized string diagnostic, not adjudication that text supports the answer. A split passage can contain the individual string fragments without allowing an answer that crosses the gap; the scorer also treats a source’s first spaced ellipsis as a conservative span boundary. Exact matching does not grade aliases. The stable slice checks ordinary accuracy when truth stays the same, not cross-session memory isolation.

Changes versus original overlap at the question level:
- idf: **1** gains, **3** losses, descriptive 95% paired question-cluster interval **[-1.23, +0.41] pp**.
- two_excerpts: **3** gains, **6** losses, descriptive 95% paired question-cluster interval **[-1.84, +0.61] pp**.

Stable answers versus overlap:
- idf: recovered **5** previously missed stable answers; lost **9** that overlap got right.
- two_excerpts: recovered **25** previously missed stable answers; lost **23** that overlap got right.

The original top-article baseline replayed at **7/492** complete pairs, **50/492** new answers, and **55/529** stable answers. There were **2090** distinct question–passage inputs evaluated by the same public QA-trained MiniLM reference. These are not measurements of a COG neural backbone or a write policy; no latency claim is made. Reported intervals are conditional on this corpus and checkpoint; they are not independent replication. Extend with a stronger grounded reader and a held-out real timeline set, before introducing memory writes or comparing deployed hardware.

[Reproduction](REPLAY.md)
