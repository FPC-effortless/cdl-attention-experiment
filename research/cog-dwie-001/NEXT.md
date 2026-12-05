# Follow-up: establish the real quality floor before making memory writes

The independent DWIE study compares equal-sized, from-scratch encoders
and matched scorers. It does not answer whether the local encoding
approach is strong enough to use outside this experiment.

1. Reproduce a practical pretrained raw-document joint extractor on
   the same 614/88/100 folds and same evaluator. Prefer the authors'
   BERT configuration if its dependencies and training assets can be
   restored and the output maps cleanly to the evaluator; check
   pretrained weights' training exposure. A pinned, compact pretrained
   encoder with the same learned entity/relation heads is an alternative
   reference, not an approximation of a modern frontier model.
2. Report split custody, entity proposal ceiling, relation recall at
   matched precision, latency and memory. Keep COG and reference
   prefill/decode or request profiling separate and compare real workload
   lengths, candidate counts and matched quality. Report where the
   lexical matching and relation scorer lose information, not aggregate
   F1 alone.
3. Keep the existing COG entity proposer and route only when a measured
   quality improvement warrants extra reads. Before optimizing a
   specialized compute tile for fixed fanout, test a trained pair
   prefilter at two or more budgets and show its recall/traffic curve.
   Do not hand the model the annotated entity spans or candidate pairs.

A benchmark claim stops at prediction. Persistent-memory commits need a
different real evaluation of correctness, revision and collateral writes.
