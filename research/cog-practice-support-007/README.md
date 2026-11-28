# Practice spacing, retention and identifiable dependencies

Two questions motivate these tests. When COG fails a factual question, was the underlying binding ever usable immediately after an update? When changing an input leaves a model answer fixed, what can be said about that input's contribution?

## Mathematical check

The independent enumerator compares every partial table of three Boolean inputs with every complete function, determines all compatible supports and checks the positive-edge and negative certificates against those supports. It also checks all eight proposed sufficient sets against projection consistency. See enumeration.json. Sets that distinguish all differently labeled observed inputs are sufficient for at least one completion; this does not make every element of a chosen set necessary. Counts apply to unrestricted deterministic functions. Support here is the set of input coordinates whose change can change the output somewhere on the specified domain.

## Training experiment

Each seed supplies eight symbolic and eight English training grids. Each grid has two history variants crossed with two queries. Each optimizer update sees two complete grids from one domain. All schedules see exactly 32 presentations per grid, with 256 total updates. Symbolic and English updates alternate. Language replay, optimizer settings, initialization, seeds, total practice, the pool and the reversal loss match across schedules. Repetitions per batch before switching within one domain are 32 for consecutive, four for spaced and one for full pass. Even consecutive same-domain presentations have an intervening other-domain update. These settings test relative spacing. The first practice order is fixed, and schedules also change how recently each fact has been practiced at the terminal evaluation.

Training uses only ordinary prompt bytes as input. Immediately before and after every update, both grids in the current batch are evaluated without gradient. Each result preserves the two four-answer success flags and the step. A previously solved grid that fails just before its next practice demonstrates loss of strict output competence across intervening updates. Such a transition cannot establish deletion of its internal representation. Success at an unmeasured intermediate step is possible. Delayed opportunities depend on prior successes. A ratio with zero opportunities is undefined. End-of-run evaluation covers the entire pool and the disjoint 192-grid symbolic and English panels from the preceding study. The immediate tests are on the same minibatch just optimized.

## Dependency experiment

The neural probe is a binary multiplexer. Two facts A and B independently take either of two different digits. A third bit selects which fact is queried. Each of 48 fixed symbolic contexts varies the digit pair, distractors and record order. Each context is evaluated exhaustively at all eight combinations; the exact native output is the unrestricted vocabulary argmax. Local relevance is evaluated separately for the three coordinates. When A equals B, changing the query cannot change the correct answer. When A differs from B, changing the query must change it. As a result, all three inputs are globally relevant within each reference cube despite many unchanged single-coordinate edges. Merely matching the contributor set can coexist with wrong answers. These finite support results do not identify the network's internal mechanism or global competence across natural language. The cube probe is a controlled mechanistic panel; it was not filtered for overlap with training histories. Generalization is evaluated separately on the canonical held grids.

We also enumerate all 70 four-input subtables per cube and compare a missing or unchanged edge to the full predicted table. We evaluate 27 newly trained models and three earlier frozen COG checkpoints whose weight hashes match their archived training records. The recovered files are the balanced trace-plus-pair checkpoints from the fact-diagnosis study; the original PRECISION-009/CAUSAL-BINDING-010 checkpoints are a separate lineage.

## Reproduction

Run each arm C, GQA and GRU for seeds 9731, 9743 and 9769 with schedules consecutive, spaced and full_pass. Use CPU PyTorch, NumPy, the sibling research directories in this checkout and the pinned corpus. Raw per-run JSON is stored as gzip in raw/results; decompress into results before running analysis. Frozen cube outputs are in raw/frozen.json.gz.

```bash
mkdir -p results
python support.py
python practice.py C 9731 spaced /path/to/trace_corpus results/C-9731-spaced.json
python frozen.py /path/to/archived/repair/checkpoints frozen.json
python analyze.py .
python partial.py .
```
