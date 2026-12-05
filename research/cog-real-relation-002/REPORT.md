# COG-REAL-RELATION-002: Does nearby sentence evidence improve the scorer?

**Decision: keep the endpoint-only scorer as the default for the next
validation. Do not make sentence routing a mandatory operation.** It
raised precision modestly at the selected F1 operating point but did
not clearly raise F1 above an equally sized scorer with no sentence
retrieval; it also lowered cross-sentence recall. Persistent writes are
still outside this model's qualified scope.

## Experiment

This is a follow-up on the same real Re²-DocRED benchmark used in
[RELATION-001](../cog-real-relation-001/REPORT.md), not an independent
external replication. The train/dev/test partitions remain separate;
the previous study had already reported on these test articles. The
split, input hashes, and score contract are unchanged: 3,052 train,
500 development, and 500 test articles; 22,244 distinct test triples.

Freeze each of the three local checkpoint encoders, entity taggers,
surface-based entity grouping and original relation heads. Train three
different 20,656-parameter residual scorers per checkpoint with matching
train examples, samples, architecture, initial weights, epoch budget
and optimizer. Selection uses development F1. The base is a replay,
not another training fit. All inference proposals come from text;
annotated entity matches, labels and evidence are evaluator-only.

- **Endpoint only:** score both entity embeddings without additional inputs.
- **Two nearby sentences:** add the two highest-ranked sentence representations by predicted mention distance. The rank minimizes sum of closest distances to the two endpoints, then their maximum, then original sentence position.
- **Two distant sentences:** equally sized topical control from the opposite end of the same distance ranking. This is not meant as a semantic corruption intervention.

Both sentence arms read at most two averaged sentence vectors per
ordered pair. Ranking still examines all sentences per pair. All
arms still score all ordered pairs; a two-sentence read is not an
end-to-end complexity claim.

## Test results

Mean across three seed-matched fits or base replays, points or percent.

| Scorer | Triple F1 | Precision | Recall | Recall when endpoints never share an annotated sentence |
| --- | ---: | ---: | ---: | ---: |
| Frozen original | 26.44 | 26.58 | 26.40 | 27.97 |
| Endpoint only | 29.62 | 29.53 | 29.74 | 30.90 |
| Two nearby sentences | 29.78 | 31.30 | 28.41 | 29.13 |
| Two distant sentences | 29.38 | 29.36 | 29.45 | 30.81 |

Nearby versus endpoint only: **+0.16 F1 points**, paired
document-bootstrap 95% interval **−0.10 to +0.42** conditional on the
three fits. Recall for the 11,962 cross-sentence relations fell
**1.77 points** (interval **−2.20 to −1.32**). Compared with the distant
sentence control, nearby sentences gave **+0.39 F1 points** (interval
**+0.12 to +0.65**), but lower cross-sentence recall.

In a separate label-only audit, 7,547 test triples had nonempty
reference evidence. For triples with both endpoints mapped from model
proposals, the nearby rule captured at least one annotated evidence
sentence in **75.12%** of cases vs. **17.41%** for the distant control
(mean across three checkpoints). One predicted group per endpoint was
chosen by original order before looking at evidence. Thus the
nearby selector does find the annotated sentences more often; the
extra context is not solving relation discrimination reliably.

An exploratory 80%-precision screen, with thresholds picked on dev,
yielded 80.4–82.2% test precision for nearby scoring, with only
0.83–3.34% test recall. This is not a memory-commit gate.

## Inference and hardware implication

One CPU thread on AMD EPYC 9V74, batch one, same seed-107 local encoder,
three interleaved repeats on 25 real articles per length quartile.
Feature hashing from published tokens through prediction materialization
is timed; disk and reference matching are excluded.

| Article tokens | Median proposed ordered pairs | Original p50 | Endpoint p50 | Nearby p50 |
| --- | ---: | ---: | ---: | ---: |
| 129–151 | 342 | 1.45 ms | 1.92 ms | 2.21 ms |
| 151–180 | 462 | 1.60 ms | 2.26 ms | 2.51 ms |
| 180–222 | 506 | 1.80 ms | 2.50 ms | 2.80 ms |
| 222–510 | 650 | 2.38 ms | 3.08 ms | 3.42 ms |

Profile includes actual candidate fanout. Keep sentence retrieval optional,
not baked into the chip interface. Compare bounded pair proposals at
fixed recall, and retain nearby evidence as a separately qualified
reranking or verification path. This CPU benchmark is not a silicon or
GPU result.

## Independent qualification

A sensible external corpus is [DWIE](https://github.com/klimzaporojets/DWIE/tree/575e0be3e6f980b77152f587b26530082f94a6c1),
real Deutsche Welle English news with original train/test tags and a
different annotation schema. The official source manifest has 802
article IDs with expected content hashes. Five evenly spaced source
records returned article text during access preflight; no model was
trained or scored on DWIE here.

Lock baseline, scorer variants, CPU profile and decision criteria
before fitting and touching the official test set. Adapt only corpus
token/span handling and relation label inventory, not evaluation
membership after seeing outputs; report article/hash coverage. The
external test is architectural replication after corpus-specific
training, not zero-shot Wikipedia-to-news transfer. Keep the endpoint-only
default if nearby routing again fails to add practical high-precision
or cross-sentence recall at a measured cost. Compare a reproducible
strong pretrained joint extractor separately before calling this
architecture competitive. [DWIE paper](https://www.sciencedirect.com/science/article/pii/S0306457321000662).
