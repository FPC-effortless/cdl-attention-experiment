# COG-REAL-RELATION-001: Local entity grounding on real documents

**Decision:** Keep the local entity proposer. Improve relation scoring and
alias resolution before feeding its predictions into COG's persistent memory.
The current model retrieves only 26.4% of the reference triples.

## What ran

Six matched CPU fits (three seeds, four epochs) with a COG-style local
token mixer and a size-matched full-attention control. The common head
tagged entity spans, grouped repeated surface forms, and classified
directed relations for proposed pairs. The two models had 369,581 and
373,021 trainable parameters, respectively, and were trained from scratch.
The study isolates an input stage for COG; it does not integrate the
persistent-state writer or measure a production pretrained Transformer.

The official Re²-DocRED Re splits use naturally occurring Wikipedia
documents and previously annotated, human-verified and rule-expanded
relation labels. Data source: [EACL 2026](https://aclanthology.org/2026.eacl-long.213/);
[pinned corpus](https://github.com/klassessg/re2-docred/tree/006412ef599a3fd6039b3746cc2d1e22fc600d62).
There were 3,052 training articles, 500 development articles and 500
held-out articles. The single exact-text train duplicate of a later
split was removed. Deduplication left 22,244 distinct directed test
triples across 96 relation classes. No gold candidates, entity spans,
evidence positions, or gold addresses went into inference. The scorer's
mapping to annotated entities happens only after prediction. See
[REPLAY.md](REPLAY.md) for the complete score contract.

## Held-out results

Seed means. F1 and percentages are shown on a 0–100 scale.

| Metric | Local composition | Full attention |
| --- | ---: | ---: |
| Directed triple micro-F1 | 26.44 | 10.51 |
| Precision | 26.58% | 10.13% |
| Recall | 26.40% | 11.06% |
| Recall when entities never share an annotated sentence (11,962 triples) | 27.97% | 12.61% |
| Reference triples with both endpoints in the predicted proposals | 70.30% | 27.88% |

Local F1 was higher on every seed. Paired document-bootstrap gap:
+15.92 F1 points (95% interval +14.72 to +17.18, conditional on the three fits).
The disjoint-sentence slice does not by itself test multi-hop reasoning.

## Where the gap comes from

Seed 107; inference uses the named model's predicted entity proposals and
a stated scorer. Thresholds were selected on dev for each condition:

| Proposer | Scorer | Test F1 |
| --- | --- | ---: |
| Local | Local | 25.87 |
| Local | Attention | 22.73 |
| Attention | Local | 11.67 |
| Attention | Attention | 10.83 |
| Local | Fitted type / order / distance counts | 11.97 |

With the attention scorer held fixed, replacing its proposals with the
local ones raised F1 by 11.90 points, recovering about 79% of the 15.04
point seed-107 gap. Entity proposals explain most of this comparison.
The local relation scorer still improves on both alternative scorers
when holding local proposals fixed. The gap between the local proposal
ceiling (70.30%) and actual recall (26.40%) makes relation discrimination
the next practical bottleneck, alongside the missing entities.
The trained count baseline uses no text beyond proposal types and
positions and was fed the same local proposals as the seed-107 neural arms.

## CPU request profile and hardware implication

One CPU thread, AMD EPYC 9V74, batch one, seed 107, 25 real articles per
length band and three interleaved repetitions per article. Request timing
runs from hashed input features computed from published document tokens
through materialized predicted triples. It excludes test reference
matching and disk I/O.

| Document tokens | Local median | Attention median |
| --- | ---: | ---: |
| 129–151 | 1.36 ms | 2.50 ms |
| 151–180 | 1.47 ms | 2.98 ms |
| 180–222 | 1.72 ms | 3.97 ms |
| 222–510 | 2.09 ms | 6.14 ms |

The longest band was 2.94× faster at the median, with higher accuracy
in this experiment. For future hardware experiments, keep separate
counters for input feature hashing, local encoding, and grouping/pair
scoring. All ordered entity pairs are still scored; the local token
mixer alone does not make the entire extractor linear. Add real
measurements of candidate fanout, cache traffic, and latency after
bounding pair scoring. These figures are CPU implementation measurements,
not a custom-chip result or matched-quality GPU benchmark.

## Next experiment

Freeze the local proposer, compare the current pair scorer against a
bounded, evidence-conditioned scorer on real documents, and measure
gains with the same proposals and matched compute. Retain an untouched
external test for architecture selection and include a strong pretrained
extractor as a separate quality reference. COG memory-write integration
should follow better precision and recall, not precede them.

Source, metrics, corpus checksums, and reproduction instructions are in
this research branch. The owner-only archive adds all six checkpoints,
reference-keyed per-document model outputs, and run logs. Raw model
outputs contain benchmark titles and indices, not the article text.
