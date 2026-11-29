# COG-LR-005: unknown local operators, evidence acquisition and active reasoning

Date: 2026-11-29. Research-only CPU study. Preceding LR-004 input manifest: 56/56 verified. Frozen original Native HH/U memory writers (single writer seed each) and six LR-003 terminal-supervised decoders (three seeds/backbone) reused without modifying weights.

## Primary grid transfer
2,048 independent randomized episodes (512 per requested computation depth 1/2/4/8). Hidden operator is an arbitrary 3-bit Boolean truth table (256 options) and spatial axis (4 options) on a toroidal binary grid. Observed demo is 4x4; query is 6x6, 8x8 or 12x12. Geometry, hypothesis-space size, simultaneous updates and query depth are supplied, but rule and orientation are hidden. No query output provided. Eight random candidate input probes; the simulated task environment can return the output of at most one selected probe. Candidate construction from constraints, enumeration, modal prediction and probe selection are engineered. COG memory is learned. Unknown/contradictory table entries are encoded as symbols C/D. All 4,734 distinct partial tables were exactly recovered by each frozen writer. Neural and symbolic candidate sets matched on every initial and updated test episode. There are no official ARC-AGI tasks here.

| Policy | Exact grids / 2048 | Unique query outputs / 2048 | Probe requests | Mean remaining hypotheses |
|---|---:|---:|---:|---:|
| Initial only | 720 | 415 | 0 | 46.8481 |
| Random probe | 1759 | 1583 | 1633 | 1.6709 |
| Maximum entropy | 2041 | 2027 | 1633 | 1.0527 |
| Query-targeted expected modal accuracy | 2039 | 2028 | 1633 | 1.0576 |

The maximum-entropy strategy wins 286 paired examples where random fails; random wins 4 where entropy fails. Paired gain 282/2048 = 13.77 percentage points, percentile bootstrap 95% interval [12.30, 15.28] pp (4,000 resamples). No evidence of a systematic advantage over query-targeted acquisition; two-example difference is small. Unique-output certification is conditional on the enumerated family, noiseless evidence, and correct/exhaustive candidate extraction. When the actual rule is present, a single candidate answer class is necessarily correct.

## Continuous executor transfer
Frozen learned decoders reused from LR-003. Compute product of binary neighboring marginals, read continuous weighted slot mixture, apply decoder and normalize its first two logits. Binary output vocabulary known; complete candidate rules enumerated and encoded by frozen native writer before use. 12,288/12,288 final outputs agree with independently calculated selected-operator outputs; 12,234/12,288 match hidden ground truth under query-targeted policy. All six decoders reproduce 2,048/2,048 rule entries (256 x8) in unrestricted 8-way argmax. Per-cell mean-field factorization is an engineered approximation, not a proof of general exactness; no intermediate discretization. Measured decoder replay approximately 0.317 s per 2048 episodes averaged over runs, excluding selection, memory preparation, and audit; not end-to-end latency or hardware efficiency.

## Learned acquisition extension
Raw patch bits plus observed output; candidate neighborhood geometry is provided. Train rule IDs 192, held-out rule IDs 64, nonoverlapping. 400 steps x128 examples x12 runs = 614,400 episode presentations. Four small modules across three independent seeds. Same input and terminal evidence labels. Aux associative module additionally gets address/value labels. Small modules are not full standalone language models. The associative architecture has learned address/value encoders and shared evidence decoder, and an engineered idempotent max union of evidence flags. Training uses soft addressing; test separately measures soft/hard. Training 4x4 observations; test 4x4, 8x8, 12x12: 1024 new grids x4 candidate orientations per size, repeated over seeds. No hyperparameter selection from these test outcomes.

| Module | Params | 4x4 exact tables | 8x8 | 12x12 |
|---|---:|---:|---:|---:|
| Assoc terminal-only (soft) | 2382 | 4607/12288 | 4202/12288 | 4123/12288 |
| GRU | 2584 | 1694/12288 | 94/12288 | 7/12288 |
| Cross-attention | 3004 | 7988/12288 | 2942/12288 | 2015/12288 |
| Assoc aux (soft and hard each) | 2382 | 12288/12288 | 12288/12288 | 12288/12288 |

One terminal-only seed (5102) succeeds perfectly, the other two fail. Not robust autonomous acquisition. Aux supervision stabilizes training, but comparison to other controllers is not supervision-matched, parameters are approximately rather than exactly matched, and none of the baselines got tuning or extra optimization. Do not infer architectural superiority.

## Integrated operator reasoning
1,024 fresh problems on held-out 64 rule IDs. All learned modules see raw observations; candidate geometries and verification/search remain explicit. Use hard associative addressing. Optional entropy-maximizing extra query; when candidate set empty use fixed random query, and when all predicted hypotheses agree no extra query is made. Infer post-probe evidence directly from concatenated raw observations. No repair with exact labels. All six assoc models also run through both actual frozen HH/U writers; these preserve the inferred evidence and produce the same output decisions. This stage uses symbolic execution of selected rules, separate from the continuous-replay experiment on the primary dataset.

| Module | Initial correct /3072 | Active correct /3072 | False-certainty after acquisition | True hypothesis retained |
|---|---:|---:|---:|---:|
| Assoc terminal |354|1023|51|1061|
| GRU |94|132|1766|3|
| Cross-attention |443|1326|772|1359|
| Assoc aux |996|3060|0|3072|
Exact reference 332/1024 initially, 1020/1024 after one probe; 828 queries. All three aux seeds match it exactly; each native writer preserves all inferred tables. False-certainty denotes a unique answer among *inferred* candidates which is nevertheless wrong; do not treat those as sound certificates. Verifying only the chosen candidate can fail to catch incomplete hypothesis sets. See independent integration audit for raw demonstration verification, coverage and exactness.

## Limitations / decision
- Synthetic fixed local binary operator grammar, supplied candidate orientations and known computation depths, deterministic simulated environment. No raw unstructured image understanding, autonomous discovery of geometry/hypothesis family, general-purpose intelligence, or official ARC-AGI result.
- Native memory writers are frozen, one writer seed per backbone. Learned acquisition adapter is new and shared, not a full independent Native HH/U retraining or modification of their canonical layers. Native writer ingest formats include full observed table with unknown/conflict labels. Native memory is not necessary for symbolic enumeration; its incremental benefit is unestablished.
- Extra probe computation is not free: evaluate 8 possibilities among consistent operators, ask simulated oracle one input/output pair. No measured end-to-end advantage versus BDH-CQ, no direct BDH-CQ comparison, no GPU, no 10M model.
- Proposed next: train matched controls with address/value supervision and compare compute; test compositional operators with unknown spatial neighborhoods and query depth, and partial/noisy evidence; independently verify evidence coverage before certifying decisions. Keep experimental, not a merge/promotion authorization.

Reproduction from archive root: `python cog_lr_005/grid005.py`, `python cog_lr_005/replay005.py`, `python cog_lr_005/acquisition005.py`, `python cog_lr_005/integrate005.py`, `python cog_lr_005/audit005.py`, `python cog_lr_005/audit_integration005.py`. Python 3 with PyTorch 2.10.0 CPU, numpy; version record included. Check `SHA256SUMS` from archive root. Re-running overwrites output files.
