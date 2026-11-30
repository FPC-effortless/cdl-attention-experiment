# ADM-009 executed local results, 2026-11-30
Separate from remote fresh-init experiment PR #150 / Actions run 46457005447. 13 initial fits (12 matched three-seed warm-basis fits and one wider U calibration) + 9 exact optimizer-state continuations. 22/22 checkpoint replays matched all recorded IID audit metrics exactly (max absolute difference 0.0).
13,200 updates, 211,200 generated training world presentations, 5,068,800 query/rollout scalar target presentations. Actual simulated physical dynamics with five coefficients, cubic and sinusoidal force terms, independent support observations, 12% response corruption, half episodes have unannounced law change. No supplied physical basis to learned arms. Not real sensor data. Warm basis from ADM-007; gates freshly initialized.
## Mean NRMSE over 3 paired seeds
| Arm | Initial IID 24 | Initial IID 128 | Extended IID 24 | Extended IID 128 | Extended OOD 24 | Extended OOD 128 |
|---|---:|---:|---:|---:|---:|---:|
| U-ADM | .2468 | .3018 | .20966 | .26392 | .22567 | .27932 |
| GQA-ADM | .2282 | .2812 | .20087 | .24749 | .23304 | .27836 |
| GRU-ADM | .4772 | .6369 | .38663 | .53684 | .42776 | .57224 |
| Calibrated supplied-basis robust prior | .26306 | .32423 | .26181 | .31620 | .28204 | .33952 |
| Learned basis alone | .8524 | 1.4173 | not continued | not continued | not continued | not continued |

Extended IID per-seed 24/128 NRMSE:
- U 901 .24625/.29977; 902 .18422/.23978; 903 .19850/.25223.
- GQA 901 .18360/.22706; 902 .23707/.28732; 903 .18195/.22808.
- GRU 901 .52904/.73876; 902 .18257/.22354; 903 .44828/.64823.
Zero 128-step divergence on these small trained recurrent/attention arms on IID and OOD panels.
Extended IID switch/stationary 24-step NRMSE: U .22947/.18493, GQA .21933/.17751, GRU .40039/.37015, supplied-basis robust prior .35051/.09345. Strong stationary analytic baseline; learned adaptation helps switched environments. GQA slightly stronger on IID; U and GQA comparable on OOD. No architecture superiority claim.
## Wider calibration
Seed 901, 600 updates, matched data and objective. U-1.059M IID 24/128 .2067667/.2551658; OOD .1949211/.2451034. U-9.347M IID .5036788/.6681598; OOD .4512152/.5148001. Wider model was slower to acquire; scaling superiority not established; remote independent 18-fit longer campaign is in progress.
## Stream and planning checks (initial U)
All three seeds: 5,536 bytes actual FP32 state including COG and full ADM statistics; max gate abs discrepancy 1.013279e-6, retention 1.192093e-7, coefficient 1.758933e-4, support prediction 9.015203e-6 over 64-row chunked vs batch inference. 384 fresh planning worlds, 64 candidates/world, 24 steps. Goal MAE / mean regret / exact optimal candidate: U .086679/.013594/.273438; robust prior .085479/.015459/.289062; cumulative supplied basis .089396/.017978/.283854. U improves regret relative to the two controls, not exact candidate accuracy. No global planner claim.
## Evidence identity and custody
COG-ADM-009_evidence.zip: 322268202 bytes, SHA-256 1f65cc8c75867539933fdf22f6c22de2c3ac6170d3823b8da3dca44a5a1cc33c. 92 archive entries, 91 manifest entries verified; 25 checkpoint files including 3 original basis parents. Original six archives remain unchanged (see EVIDENCE_INDEX.md).
Local binary Git commits d84c3bc2c3d88d5ceffbe42dde7c1d1d8f963238 and 8c7c51f (abbreviated); 32 MiB parts. The local runtime cannot directly push binary objects; do not claim remote binary custody. The complete source, per-seed original JSON, logs and all checkpoints are inside the locally verified archive. Public GitHub source and this summary are persistent; historical binary source and checkpoints require separate private transfer. No merge or canonical promotion.
