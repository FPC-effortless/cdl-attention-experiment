# COG-DWIE-001: independent news-article qualification

**Decision: Keep the endpoint-only scorer as the default. Do not require sentence routing in hardware.** This closes the comparison
of the two scoring designs, not qualification of COG as a competitive
extractor or as a safe persistent-memory writer.

## Data custody and test setup

All **802** DWIE Deutsche Welle article bodies matched the original
article hashes and annotated character offsets. I verified the
[DFKI text mirror](https://huggingface.co/datasets/DFKI-SLT/DWIE/tree/4c7962803a9764b8ea5672dfcfbf3b0d62a77877)
against the [original source manifest and annotations](https://github.com/klimzaporojets/DWIE/tree/575e0be3e6f980b77152f587b26530082f94a6c1).
I used 614 official training articles for fit, 88 for model selection,
and all 100 official test articles. There were 2,683 unique directed
test triples; 1,301 met the registered disjoint-sentence criterion.
54 of the 5,433 test mention spans did not map to a single span in the
fixed tokenization. No answer or triple was dropped for this reason.
The overall denominator includes the label not seen in training.

Six matched from-scratch encoder fits, nine matched frozen-encoder
readout fits, and three base replays. Checkpoints and thresholds were
chosen on dev. No supplied entity mentions, addresses, or evidence
sentences enter inference. This tests architecture after training on a
different real corpus; it is not zero-shot transfer of weights from
Wikipedia. See the [locked protocol](PREREG.md).

## Results

The local encoder scored **16.32 F1** vs.
**7.22** for matched full self-attention,
a gap of **9.10 points**
(paired document bootstrap: 7.17
to 11.07, conditional on the three fits).
The frozen local proposals exposed both endpoints of
68.15% of reference triples vs.
41.56% for the attention models.
This was not a comparison with a modern pretrained model.

| Fixed local proposals and scorer | Triple F1 | Precision | Recall | Cross-sentence recall |
| --- | ---: | ---: | ---: | ---: |
| Original local scorer | 16.32 | 14.41% | 19.13% | 21.55% |
| Endpoint-only residual | 19.18 | 17.42% | 21.90% | 25.75% |
| Two nearby sentences | 18.60 | 16.83% | 21.90% | 24.98% |
| Two distant sentences | 18.61 | 16.01% | 22.35% | 26.18% |

Nearby minus endpoint-only: **-0.58 F1 points**
(95% paired interval -1.01 to -0.16);
**-0.77 points** for cross-sentence recall
(interval -1.38 to -0.20).
These intervals resample test documents while holding fitted seeds fixed.

## Predeclared selection gate and hardware measurements

- Fail: recall at least one point
- Fail: cross sentence gain interval above zero
- Pass: loses no more than one f1 point
- Fail: longest band cpu median overhead at most 15 percent

On 940–1679 benchmark tokens, one CPU thread
on AMD EPYC 9V74, batch one, the endpoint-only median was
**8.26 ms** and nearby was **9.76 ms**
(18.23% overhead, p95 12.38
and 15.98 ms). This band had a median of
1980 ordered candidate pairs.
In a separate base-encoder benchmark on the longest documents, local was
6.90 ms vs. 77.84 ms for matched full
attention, or **11.28×** lower request time. These are measured
CPU results at different achieved quality, not accelerator data or
matched-quality throughput. The residual scorer still evaluates all
ordered entity pairs.

## What to change next

Do not treat mandatory sentence proximity as the solution to relational
reasoning. Improve the pair scorer against a practical pretrained
raw-document reference before changing persistent writes. Then
measure whether bounding candidate-pair fanout preserves recall.
The DWIE authors provide a joint extraction implementation and BERT
configs; no ready-to-run task checkpoint from their repository was
confirmed in this turn. Their paper uses its own scorer, so published
numbers are not used as a head-to-head baseline here.

[Replay and data provenance](REPLAY.md). The private handoff includes
the learned checkpoints, per-document predictions, source verification
receipt, and logs, without redistributing article text.
