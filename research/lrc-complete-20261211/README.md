# LRC execution campaign, 2026-12-11

Status: first execution tranche; not completion of the full requested research program.

## Completed work

- Recover original trained LRC and MemNet checkpoints from the verified published handoff.
- Evaluate 20,000 generated worlds (10,000 IID and 10,000 withheld pair), shared across three checkpoint seeds. These remain the original small, synthetic vocabulary task.
- Implement batched bounded candidate reads and vectorized posting-table preparation with explicit overflow and score-tie nulls. Two probes, capacity two, at most four candidate slots per hop. Codebook scoring still compares 16 codes.
- Compare original and optimized selection/logits, including permutation, tie and overflow panels.
- Measure original LRC, optimized LRC and MemNet under identical prepared/full-call timing scopes and batch sizes.
- Full SQuAD v1.1 development retrieval-coverage benchmark: 10,570 authentic questions, five distractor loads, vocabulary/IDF fitted only on training sentences. This is a lexical retrieval control, not a trained LRC or MemNet QA model.

## Still incomplete

Authentic-text LRC/MemNet training and answer EM/F1; learned growing-address indexing; supervision-fraction/curriculum ablations; directional custody/conflict integration; long-output generation; GPU qualification. No claim that these missing experiments have run. No hypothesis about general language capability is established by the frozen-task results.

## Reproduction

Base repair code: 3f71af6eb53827eb7eb3c74e10964f70e8e84460.
Dependency/evidence handoff: 566ba9933a35cf88a55f830891d8d6e33d6ca524.
This branch includes the handoff artifacts. Run its hash-checking restore.py first:

```bash
python artifacts/lrc-route-repair-002/restore.py --destination restored
export PYTHONPATH="$PWD:$PWD/restored"
export LRC_CHECKPOINT_DIR="$PWD/restored/LRC_ROUTE_REPAIR_002/confirmation"
python research/lrc-complete-20261211/qualify.py
python research/lrc-complete-20261211/frozen.py
python research/lrc-complete-20261211/parity_final.py
python research/lrc-complete-20261211/timing.py
curl -L --fail https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json -o /tmp/squad-train.json
curl -L --fail https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json -o /tmp/squad-dev.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python research/lrc-complete-20261211/real_coverage.py
```

Dependencies: Python 3.11+, torch, numpy, scipy, scikit-learn. Exact execution environment is recorded in results/environment.json. Run timing.py alone with no competing experiment. Results are hardware-specific. frozen.json timings came from an earlier implementation and partly overlapped another process; use timing_isolated.json for latency conclusions. frozen_v1.py retains that implementation. parity_final.json and qualification.json qualify the final implementation.

The full-corpus lexical experiment uses the original answer paragraph plus deterministic random distractor sentences; these are not adversarially chosen hard negatives. The nominal 16-sentence panel retains all original paragraph sentences, so some requests exceed 16. Answer-containing sentence labels are evaluator-only. Questions whose annotated answer crosses a split boundary remain in the denominator. Top-k coverage follows scoring ALL supplied candidates; it does not demonstrate bounded search complexity. Sentence retrieval is not answer exact match. The familiar development set is an exploratory benchmark, not a new sealed final test.

Timing includes tokenized model inputs through logits. Tokenization, loading and generation are excluded. MemNet prepared mode caches both hop key/value projections; full mode uses the unchanged original forward. Timings are per batch, not per example. No weights were retrained or selected using these fresh panels.
