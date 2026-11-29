# COG-LR-004 — verified bounded reasoning and exact state pruning

## Provenance and protocol
143/143 prior manifest entries verified. Six LR-003 structured-end controllers and frozen HH/U memory banks reused. Six new 34,757-parameter MLP rankers trained for 300 updates x 256 examples (460,800 presentations total) on shortest residual-distance labels 0–3 or >3, including off-policy states. Frozen backbones not retrained. Paired evaluation of 4,096 new synthetic episodes (512 per true program depth 1–8) across all six fits: 24,576 evaluations, not independent tasks. All six decoded tables equal true maps on evaluated episodes; maps in distinct LR-003 held-out pool. Zero exact overlap with LR-003 policy evaluation (map pair, five input states, true program); held-out maps are reused. Inference only receives maps, four demonstration pairs and query, no true depth/target. Uniform hypothesis space: all 510 nonempty binary programs up to length 8. Reference returns lexicographically first shortest consistent program; not a Bayes-optimal upper bound.

## Learned results
| Beam width | Mismatch correct / 24576 | Learned correct / 24576 | Learned mean edges |
|---|---:|---:|---:|
|1|7758|12329|9.714|
|2|11286|15730|14.659|
|4|14682|18292|20.345|
|8|17544|19896|26.711|
|16|19458|20738|33.142|
Learned width 4 yields 74.43% accuracy versus 59.74%; verifies 21,216/24,576 (86.33% coverage), vs 16,902 for mismatch. 19.11% fewer logical generated edges than mismatch width 4 but 9.606 neural candidate scores per episode; measured batched search time across six runs ~0.518 s versus ~0.079 s. Not a wall-time speedup. Width 16 verifies 23,944/24,576 (97.43%) and 84.38% accuracy. Width 4 with exact fallback solves all support constraints (3,360 fallbacks); 21,248/24,576 true answers (86.46%), 14,988/14,988 identifiable. 34.380 logical edges per episode. It may choose different support-consistent answers on ambiguous episodes. Continuous original LR-003 controller replays hybrid and merged BFS: 24,576/24,576 agreement each, including correct stopping at selected program end. No autonomous learned stopping by difficulty or unrestricted verification. Ranker trained with oracle suffix-distance supervision; beam, exact verification and fallback engineered.

## Exact search extension
After primary results, fixed collision-pruning follow-up protocol. State is tuple of current support trajectories plus query. Equivalent tuples under fixed deterministic maps have identical reachable outputs for every common suffix. BFS keeps shortest lex-first representative; root not marked visited until a positive-length path reaches it. If two demonstration trajectories collide while their goals differ, no deterministic common suffix can satisfy both; prune. All 4,096 episodes preserve first program and complete answer set under max depth 8, including ambiguity, compared to independently enumerating 510 strings.
| Exact algorithm | First-solution mean generated edges | Full-space mean generated edges | Median first-solution CPU microseconds/task |
|---|---:|---:|---:|
|Sequential BFS|33.054|510.000|17.130|
|State merging|28.850|217.996|17.291|
|Merging + collision prune|16.820|86.092|14.749|
49.12% fewer edges to first solution, 83.12% fewer to certify possible answer set vs sequential BFS. Five serial timing repeats same process; 13.90% lower median first-solution search time, excluding neural preparation, replay, data conversion. Full-space timing not measured for pruning; do not interpret edge reductions as latency or energy ratios. Vectorized exhaustive and scalar merging have different implementations. All exact methods predict 3,550/4,096 (86.67%), with 2,498/2,498 identifiable (60.99% of cases). 1,598 ambiguous cases; no unique answer determined by demonstrations within the bounded hypothesis class. Exact BFS is an engineered optimization, not new learned intelligence. The 24,576 continuous replays of merged first programs apply equally to collision pruning, which selects exactly the same programs.

## Audit and limitations
Independent audit enumerates actual program strings on original maps, verifies target, no duplicate episodes, pairwise shared test rows and 206,655 returned programs across 11 beam/hybrid configurations, plus original continuous replay agreement. 6 seeds/backbone combinations reuse two frozen pretrained backbones and 3 controller training seeds. Neither full-architecture superiority nor ARC-AGI performance, hardware efficiency, 10M scaling, or general-purpose learned reasoning established. Discrete decoded tables are used for search; continuous original controller only replays selected programs. The search horizon, two operation families, verifier and pruning rule are supplied. Results favor exact pruning for this domain. Next: increase operation diversity and memory size, compare neural rule discovery in environments with unknown operators and noise; measure end-to-end preparation, search, replay and wall time; add a genuine recurrent baseline and ARC-style held-out task families.

## Reproduction
Archive retains run.py, audit.py, protocols, source dependency files and checkpoints/cache. Extract at a common root preserving cog_lr_002/, cog_lr_003/, cog_lr_004/. Python with PyTorch 2.10.0 CPU and NumPy. For each kind HH/U and seed 3101/3102/3103 run `python cog_lr_004/run.py KIND SEED`; then `python cog_lr_004/audit.py`. Raw predictions in compressed NumPy arrays; primary summary JSON and independent audit JSON included. SHA256SUMS paths relative to archive root. Input verification log verifies the original LR-003 manifest; only required subset of inputs bundled here.
