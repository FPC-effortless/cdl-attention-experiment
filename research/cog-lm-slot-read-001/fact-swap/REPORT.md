# COG-LM-FACT-SWAP-001 — restored-state evidence comparison

Follow-up to [the three matched GPU training runs](../REPORT.md). All inference checkpoint hashes matched those training receipts; no retraining, architecture change, model selection, or official test access.

## Answer results (CPU replay of GPU-trained weights)

Each pair uses two 512-byte excerpts of dated published news from the [authors’ pinned CLARK-News release](https://github.com/belindal/ERASE/tree/b93f898780b3cf40fedd4e9a00c51af9a27688bc/CLARK_news/full). The final question and answer cue are identical for both histories. The far condition inserts 512 identical unrelated news bytes before the final question. Reset removes all evidence. COG receives the question only after the state is serialized and loaded, with no old tokens replayed. For the first three pairs per arm and distance, a separate full-input forward pass checked parity.

| Model | Free generation: both correct, near | Free generation: both correct, far | Forced scoring: correct flip, near | Forced scoring: correct flip, far | Far: preference moved right |
|---|---:|---:|---:|---:|---:|
| native | 0/38 | 0/38 | 1/38 | 1/38 | 21/38 |
| local | 0/38 | 0/38 | 1/38 | 1/38 | 21/38 |
| history | 0/38 | 0/38 | 1/38 | 1/38 | 21/38 |

A strict forced-scoring flip prefers each answer in its own dated context, using average log likelihood per byte; labels are used only for scoring candidate strings, not in the open-generation prompt. A directional preference change does not require a correct answer. Reset had zero strict or directional flips in all three arms; identical rows were canonicalized after checking <1e-5 numerical difference. The archive preserves uncanonicalized output as well.

- History minus native, strict far flip: +0.00 percentage points (descriptive paired question bootstrap 95% interval +0.00 to +0.00).
- History minus local, strict far flip: +0.00 percentage points (descriptive paired question bootstrap 95% interval +0.00 to +0.00).

**Decision: do not adopt history routing.** Open-answer generation is at the pair-level floor even with the evidence immediately before the question. This run cannot isolate a failure unique to long-term memory. Identical strict flip outcomes produce a zero-width resampling interval on this panel, not evidence that the architectures are equivalent.

CLARK questions are Wikidata-derived. The evidence annotations supply the source choice for this controlled test, and the 38 admitted question pairs are selected for exact answer-string coverage, not a representative sample. Natural passages differ in more than the changed fact. This is not an in-session overwrite test or a test of unrelated-fact preservation. No gold addresses, oracle answers or answer candidates appeared in the free-generation inputs.

## GPU decode timing

NVIDIA RTX PRO 6000 Blackwell Server Edition, PyTorch 2.11.0+cu130. Batch one, 1,024-byte prefill, 24 randomized paired rounds of 64 one-byte eager forward calls. Prefill, sampling, tokenization, transfer and complete-request costs are excluded. These are percentiles of block-average ms/byte, not single-byte service percentiles.

| Model | p50 ms/byte | p95 ms/byte |
|---|---:|---:|
| native | 10.598 | 10.836 |
| local | 10.737 | 10.949 |
| history | 10.773 | 10.842 |

History minus local paired median: +0.028 ms/byte (descriptive round bootstrap 95% -0.007 to +0.080). A small overhead against native is observable on this implementation; do not infer application latency from these measurements.

## Evidence and reproduction

- Panel: 38 of 480 preliminarily eligible transitions; one matched pair per question. Panel IDs SHA-256: `00eceb5c39ba1d3d9b76d31b705c9f219e2641cb51245e9d562207884d5847fe`.
- Canonicalized per-case receipt SHA-256: `2c2ec049b2e562a97366a50b90992161accc2797e88d16ba58f25d7994c49cd7`; GPU timing receipt SHA-256: `4548d964fde6df0ab54f87212fc85d8c2127254a5d1b6938926bbcd851b9cf9e`.
- [Replay instructions](REPLAY.md), [panel construction](panel.py), [checkpoint evaluator](eval.py), [GPU timing](molab_latency.py), [receipt validation](verify.py). Raw text, unpublished checkpoints and per-case receipts are not placed on GitHub.
