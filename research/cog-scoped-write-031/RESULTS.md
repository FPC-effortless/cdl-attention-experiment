# COG-031 conditional writes and protection of prior facts

Seven-letter first-edit sources, far rule, repeated fact values, four people, three previously trained COG-029 seeds. Each fresh panel contains 48 unique underlying worlds shared across seeds. Every final answer is a byte-vocabulary argmax. Immediate acquisition requires recalling each of the last two facts at its first availability. A target reversal requires both opposing rule answers to be correct; a strict success requires all 16 final answers. Each panel has denominators 1,152 / 288 / 144.

| Panel | Checkpoint | Immediate | Reversals | All 16 |
|---|---|---:|---:|---:|
| Historical diagnostic | COG-029 | 821 | 191 | 14 |
| Historical diagnostic | Joint COG-031 | 867 | 192 | 24 |
| Fresh A | COG-029 | 801 | 175 | 25 |
| Fresh A | Joint COG-031 | 882 | 172 | 33 |
| Fresh B | COG-029 | 770 | 167 | 15 |
| Fresh B | Joint COG-031 | 832 | 178 | 22 |
| Fresh C | COG-029 | 783 | 168 | 16 |
| Fresh C | Interpolated COG-031 | 882 | 181 | 24 |

Joint COG-031 recovered 66 of the 150 previously identified comparator-sensitive immediate failures, and 75 of the entire subset of 252 late acquisition failures. It lost 53 other previously correct immediate answers on the historical panel. A+B joint paired deltas were +143, +8, +15. The 95% paired world-bootstrap count intervals were [71,217], [-17,33], [4,26]. C-only deltas were +99, +13, +8 with intervals [68,131], [-2,28], [2,15]. Intervals hold three seeds fixed, resample underlying worlds with all seed observations together and are unadjusted across outcomes. Rank and fit choices used a separate 12-world development set. The interpolation family was introduced after examining panel A, so its independent assessment uses panel C. Two candidates must be distinguished when interpreting replication.

## Implementations

The scope gate was fitted from the existing comparator input at word ends on 16 labeled training worlds per seed. A 129-coefficient weighted ridge classifier assigns higher scope to revision source ends. Its clipped score scales the learned sample probability. Inference consumes the parent model's byte-derived features. There is no parsed clause label or occupancy oracle at inference. This adds 129 fitted scalars in variants that use it. The fit is grammar-supervised.

The frozen-model screen crossed three levels of scope with five levels of an online write-direction adjustment that attenuates the component parallel to M M-transpose k, with memory in address-by-value orientation. This is a rank-one occupied-memory proxy, not the exact null space of prior owners’ read queries. The primary trained comparison used the exact first-layer perturbation penalty at labeled training writes: g squared times squared value residual times mean squared overlap of write address and prior non-target final read queries. The queries and pre-write matrix are detached in this auxiliary loss. Only existing write gain and address projections were fine-tuned, with 80 worlds per seed and arm. Ordinary classification uses all four owners; the extra penalty needs training-time owner alignment. The final models use no inference-time projection. An explicit energy-threshold controller and a stored basis of prior owner queries were not evaluated.

The development screen evaluated 15 configurations × 3 seeds. The matched training comparison comprised 4 conditions × 3 seeds (12 independent continuations). The follow-up reused checkpoints across 18 interpolation settings × 3 seeds and selected by the minimum development improvement in accuracy across all three measures. Fresh C used equal-weight interpolation of a penalty-only checkpoint and a scope-only checkpoint with half-strength comparator scoping. None of the interpolation settings required additional training.

## Controls and limitations

On fresh A, frozen full scope alone scored 967 / 143 / 30 and half-strength online protection alone 745 / 146 / 18. Trained controls scored 906 / 168 / 25 (answer loss alone), 832 / 188 / 24 (interference penalty), 989 / 155 / 37 (scoping), and 882 / 172 / 33 (joint). These conditions trade acquisition against revised-owner retention. The selected candidate has no demonstrated lower bound of zero loss on reversals. Strict success remains low. Replacing every initial assertion tag Log with Note on fresh B gave 1/288 baseline and 3/288 joint reversals; both had zero strict successes. One changed word and one changed prompt length covary in this test. No inference speed, prose-quality, model scaling, or broad language-transfer claim follows.

## Reproduce

Use the parent COG-029 repository dependencies and its three prefix checkpoints. Run study031.py, fit031.py, replicate.py, report031.py, mix031.py and replay031.py, with PYTHONPATH as in COG-029. replay031.py also requires the COG-030 raw replay and acquisition results. load031.py reconstructs either candidate from the archived updates. Machine-readable records contain per-world scores per seed, fitted scope coefficients and all trained updates.
