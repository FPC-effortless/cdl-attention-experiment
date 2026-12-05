# COG-REAL-RELATION-001: Reproduce the experiment

Study: named-entity span detection and document-level, directed relation
extraction on natural Wikipedia documents. No generated test text was used.
[Benchmark paper](https://aclanthology.org/2026.eacl-long.213/).
Use the train/dev/test Re splits in the [official Re²-DocRED repository](https://github.com/klassessg/re2-docred/tree/006412ef599a3fd6039b3746cc2d1e22fc600d62).
The authors' revisions use model-proposed relations with human verification
and rule-based expansion. The upstream corpus is CC BY-SA 4.0; retrieve it
from the authors. This package does not redistribute source document text.

## Source and environment

Python 3.12.16, NumPy and PyTorch 2.10.0+cpu. Run from this folder:

```sh
git clone https://github.com/klassessg/re2-docred.git upstream
git -C upstream checkout 006412ef599a3fd6039b3746cc2d1e22fc600d62
python audit.py
for seed in 107 113 127; do
  for arm in local attention; do
    threads=1
    if [ "$seed" = 107 ]; then threads=2; fi
    python -u train.py --kind "$arm" --seed "$seed" --epochs 4 --threads "$threads"
  done
done
python analyze.py
python swap_proposals.py
python type_prior.py
python measure_requests.py
```

`AUDIT.json` contains SHA-256s of the exact database inputs. After training,
`analyze.py` rescans every test prediction before reporting results, and
draws 4,000 paired bootstrap samples of documents with the three trained
seeds held fixed. Compare integer prediction counts before floating-point
summaries. CPU timing is hardware- and runtime-dependent. Measure with no
other experiments executing to reproduce the timing protocol. Use
`sha256sum -c SHA256SUMS` inside the private archive. Checkpoints are
PyTorch state dicts; the source uses `weights_only=True` to load them.

## Model and test contract

- 96 directed relation codes. Two residual context blocks, one learned
  BIO entity tagger, and the same entity-pair scorer. Context mixing alone
  differs: kernel-width-3 convolution versus full self-attention.
- Identical train documents, input representation, embedding width,
  supervision, optimizer, epoch count, and dev threshold grid. Both start
  from scratch. For reproducible entity keys, group exact casefolded
  surface spans, not annotated aliases. Both have the same cap of four
  repetitions per exact surface key. Neither has persistent session memory.
- Filter exact casefolded flattened document overlap forward from train
  and dev (one train article removed). Duplicate relation entries are
  counted once per article in the gold sets. All 500 test articles remain.
- On dev/test, BIO proposes spans from document tokens; all proposed
  ordered pairs are scored without supplied candidate pairs, evidence
  positions, reference mention boundaries, or gold entity addresses.
  The evaluator alone maps proposed spans to benchmark entity clusters by
  exact span overlap, resolving group disagreement by a unique plurality.
  Unmapped outputs remain false positives if emitted. Mapped duplicate
  predictions are deduplicated; conflicting clusters are unresolved.
  This explicit scorer is not the paper's own leaderboard protocol.
- Primary metric is micro triple F1. A disjoint-sentence relation joins
  entities for which no annotated head mention shares a sentence with
  any annotated tail mention. This slice does not prove multi-hop reasoning.
- Proposal coverage is the fraction of annotated relation triples whose
  endpoints both resolve from at least one proposed surface group. It is a
  diagnostic using labels in the evaluator, not a supplied inference signal.
- Seed 107 swap uses only model-predicted spans from the other arm, with
  thresholds recalibrated on dev. A count baseline fits directed
  entity-type/distance frequencies on training data, then runs on the
  same learned local proposals as the seed-107 neural comparison.
- Request benchmark uses 25 real held-out documents in each of four length
  quartiles, batch one, one thread, three interleaved repetitions.
  Measures feature hashing from published tokens, encoding and tagging,
  grouping, pair scoring and materializing predicted triples. It excludes
  disk and evaluation-only matching. It is not a matched-quality GPU,
  streaming-state, or silicon benchmark.
