# COG-LR-008: autonomous discovery component pilots

## Qualification verdict
LR-008A failed the prespecified generalization gate. LR-008B (exploratory follow-up) passed the restricted local linear operator-state test at four evidence sweeps, including withheld permutations and displacements. Both untrained delta and ridge regression match trained delta. All tested B methods fail nonlinear two-pixel exact-grid prediction. General-purpose autonomous discovery, full HH/U integration, adaptive stopping, and ARC-AGI remain unqualified.

## A: raw demonstration-conditioned dynamic kernel
All 12 training runs completed: 44,800 episodes per run; equal online streams within each seed; final checkpoints; no hidden operator labels.

| Method | Parameters | ID exact (%) | Held-out combinations (%) | Unseen permutation (%) | Unseen geometry (%) | Both unseen (%) | Larger grids (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| delta | 37137 | 82.42 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| sum | 37137 | 56.02 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| attention | 37344 | 38.70 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| gru | 37752 | 7.94 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## B: evidence-induced continuous local operator state
Fresh experimental partition and test episodes; distinct from A, but not a fully independent post-selection confirmation. 3 trained runs (1,371 parameters each), 3 parameter-free controls; train query cross-entropy only at 4 sweeps. Fixed 3×3 circular neighborhood, four colors, local linear readout. No operator catalogue, supplied displacement, intermediate supervision, or test-time parameter update. Repeated sweeps reuse the same two demonstrations.

| Method | Sweeps | ID | Combination | Unseen permutation | Unseen displacement | Both | Larger | Many-to-one | Nonlinear | Paired counterfactual | CPU ms/grid, combination* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sum | 1 | 15.62% | 15.72% | 16.21% | 13.28% | 14.26% | 92.29% | 11.91% | 0.00% | 5.66% | 0.0275 |
| ridge | 1 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 0.00% | 100.00% | 0.0387 |
| delta | 1 | 91.50% | 91.31% | 92.19% | 91.31% | 92.09% | 100.00% | 78.42% | 0.00% | 86.23% | 0.0323 |
| delta | 4 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 0.00% | 100.00% | 0.0871 |
| delta | 16 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 0.00% | 100.00% | 0.5074 |
| learned_delta | 1 | 92.29% | 91.86% | 92.97% | 84.86% | 85.51% | 100.00% | 75.16% | 0.00% | 87.27% | 0.0403 |
| learned_delta | 4 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 0.00% | 100.00% | 0.0892 |
| learned_delta | 16 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 0.00% | 100.00% | 0.3020 |

*Batched component-level timings measured under concurrent CPU jobs, not a controlled latency benchmark. Do not infer hardware or end-to-end advantage. Ridge uses a generic linear solve; it is not a learned reasoning baseline or a supplied operator lookup. No equal-parameter comparison between trained and parameter-free B arms is claimed.

## Audit
Independent target regeneration uses index-coordinate indexing, not the generator roll operation. All 12,288 primary synthetic permutation/displacement episodes across A and B were uniquely identifiable within the generating family. This is not uniqueness over all conceivable functions. Scores and paired counterfactuals independently recomputed from stored predictions. No checkpoint re-execution or external audit was conducted.

- LR-007 inherited hashes checked: 56
- A dataset records audited: 7,168; B: 9,216 (includes counterfactuals)
- A prediction records: 110,592; B: 157,696
- Total training episode presentations: 672,000

## Next mandatory qualification
Learn an operator representation for nonlinear and compositional problems from raw demonstrations, without predefined operator IDs or rule tables. Distinguish learning of generic primitives from exhaustive engineered search, use matched recurrent/attention controls, frozen held-out task families, evidence ablations, calibrated uncertainty and a passive ARC benchmark. Do not promote into canonical COG until actual Native HH and U are tested.

## Reproduction
Use Python 3, NumPy and PyTorch. `python run008.py --prepare`, `bash train_all.sh`, `python run008b.py --prepare`, `bash train_b.sh`, then `python audit008.py`. Shell launchers contain the original experiment directory; update to the extraction directory if necessary. `split*.json`, `test*.npz`, `*_pred.npz`, logs, final checkpoints and JSON metrics included. No repository changes or remote compute.
