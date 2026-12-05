# Next tests: preserve cross-sentence quality, then limit pair scoring

First hold the COG entity proposals fixed and compare native endpoint
scoring to relation-score distillation from MiniLM on the train articles.
Keep MiniLM outside deployed COG. Use dev to select thresholds and retain
source-disjoint data for promotion. Measure cross-sentence precision and
recall against the current scorer. Only then apply the hardware gate below.

The DWIE endpoint-only path still sends every ordered entity pair through
the 64-relation scorer. Do not design the hardware around dense scoring
or introduce sparse pair pruning until measuring this trade-off.

## Hold fixed

- Freeze the three COG local proposer and endpoint-scorer checkpoints.
- Run the learned ranker only on proposed entities, without gold
  addresses, mention spans, evidence, or candidate-pair hints.
- Fit the ranker on the known training folds only. Use the annotated
  positive entity pairs as training targets; compare teacher
  distillation from the frozen scorer as a separately labeled arm.
- Keep typed distance/order counts and uniform sampling as controls;
  preserve the unpruned scorer as the exact reference.

## Search and gate

Try an eight-dimensional directed bilinear ranker plus cheap type and
token-distance signals. Score the expensive relation stage only for
the accepted candidate set. Compare a per-document budget of
128/256/512/1,024 directed pairs with per-source budgets of 4/8/16.
Choose one policy on dev, not by reading test outcomes.

Qualification against unpruned COG: retain at least 98% of the baseline's
correct triples and at least 98% of its correct cross-sentence triples;
lose no more than 0.5 F1 points; reduce p95 complete request time by
at least 20% in the longest band. Report total candidate comparisons in
the ranker too; a cheap dense ranker is not the same as an end-to-end
linear system. Count gathered state, score buffers, output
materialization, and peak process memory separately. No claim of
memory-write safety follows from this extraction benchmark.

Any quality recovery from a pretrained teacher is a separate experiment:
measure entity proposal coverage and conditional relation errors when
only one changes. Do not copy in the whole pretrained encoder and
describe the extra work as an efficiency improvement.
