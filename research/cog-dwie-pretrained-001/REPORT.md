# COG-DWIE-PRETRAINED-001: comparison with a frozen MiniLM reference

Three learned extraction heads on pinned frozen MiniLM, evaluated with the
same scorer and all 100 official Deutsche Welle test articles used for
[the endpoint-only COG decision](../cog-dwie-001/REPORT.md). This is a
practical pretrained comparator, not a parameter-matched ablation or a
leaderboard claim. Neither model receives test entity spans, candidates
or evidence locations.

## Measured quality

| Model | Relation micro-F1 | Precision | Recall | Cross-sentence recall |
| --- | ---: | ---: | ---: | ---: |
| MiniLM + learned heads | 20.93 | 17.90% | 25.23% | 30.67% |
| COG endpoint scorer | 19.18 | 17.42% | 21.90% | 25.75% |

MiniLM was **1.75 F1 points higher** at the tested operating
points (paired document-bootstrap 95% interval for MiniLM minus COG:
**-0.43 to 4.11**).
MiniLM's predicted spans provided both endpoints of
61.19% of annotated relations; the prior
COG value was 68.15%. Accuracy uses identical test relation keys, though
the encoder, pretraining exposure and training budgets differ.

The MiniLM encoder has 22,713,216 frozen parameters and the
trained extraction head has 31,173. Feature alignment missed
0 of
509,174 token positions across
train, dev and test. Unaligned input words map to zero vectors, not
annotated representations. The public model revision was fixed before
training. Checkpoint and classification threshold selection used dev
only. Raw article text and frozen contextual vectors are not archived.

## Matched reachability diagnostic

On gold relations whose endpoints could be resolved from **both models'
predicted spans**, MiniLM recovered **42.12%**
and COG recovered **34.43%**. On the
cross-sentence part of that intersection, the respective recalls were
**47.34%** and
**36.95%**. This subset is constructed
after predictions for diagnosis only. It does not hold all candidates
or the learned heads fixed, so it motivates a same-proposal scorer
comparison rather than proving a causal mechanism.

## Complete request measurements

Seed 107, one CPU thread, one article per request, 12 held-out articles
per length band, three interleaved repetitions per article. MiniLM
recomputes all contextual windows. Both include token feature
preparation, learned entity prediction, pair scoring and result
materialization. Disk, model-loading and label-only evaluation are
excluded. Times in milliseconds. Largest-band endpoints are 940
and 1679 tokens.

| Article tokens | COG p50 | MiniLM p50 | COG p95 | MiniLM p95 |
| --- | ---: | ---: | ---: | ---: |
| 40–390 | 2.72 | 152.88 | 3.94 | 203.91 |
| 394–586 | 3.70 | 227.61 | 5.49 | 243.50 |
| 587–930 | 5.90 | 323.56 | 9.54 | 420.27 |
| 940–1679 | 8.48 | 467.78 | 14.08 | 705.71 |

In the largest band, the MiniLM-to-COG median ratio was
**55.16×**.
The process-level peak RSS in separate runs was **352.1 MiB
COG vs. 501.5 MiB MiniLM**. That includes the Python runtime,
libraries, model loading and the held-out input objects; it is not
activation-only or a matched-quality memory benchmark. The underlying
model files were 1.48 MiB for the two COG state dictionaries,
and 86.66 MiB for MiniLM's base model before its learned head.
These are CPU measurements, not a silicon or GPU result.

## Decision and scope

Keep the qualified COG endpoint-only architecture as the low-cost
candidate and do not promote either extractor to persistent-memory
writes from these scores. Treat the practical reference as a measured
quality/cost comparison, not a claim about Transformer subclasses.
First hold the predicted COG entity proposals fixed and test a stronger
relation training objective with no pretrained encoder in the deployed
student. Identify whether it improves the cross-sentence slice. Then
measure the quality lost at a trained pair-candidate gate and use that
result to choose between dense scoring and a bounded fallback. Preserve
an additional untouched corpus for any stronger release claim.

[Reproduction instructions](REPLAY.md). Exact trained heads and
predictions are in the owner-only handoff. The released frozen encoder
can be reacquired from its pinned source and verified with the published
checksums.
