# COG 019 results

The stalled model writes a weak distinction between two matched factual worlds and its final answer margin barely responds to that distinction. In 960 changed-answer cases per seed, the mean Frobenius norm of the factual bank change was 0.091 / 2.227 / 0.996 (seeds 9731 / 9743 / 9769). The gradient norm of the donor-minus-original answer margin with respect to that bank was 0.0070 / 13.51 / 7.65. Their mean signed cosine was 0.010 / 0.199 / 0.106. Transplanting only the donor bank actually shifted that margin by +0.000005 / +11.726 / +2.012 logits. Zeroing the original layer-one background bank before the question changed correct single answers from 312 to 312, 899 to 344, and 514 to 317 respectively (1,280 questions per seed). These measures identify an extremely weak functional route in the stalled checkpoint. They cannot date the onset of the failure or distinguish historical optimization trajectories.

The write keys are not constant. Centered covariance effective ranks on a balanced four-person by four-value grid were 2.78 / 2.66 / 3.17. Recognizing a familiar person from a digit-write key, with the test digit omitted from centroid training, yielded 8 / 16 / 4 correct out of 16. On fresh names the counts were 5 / 8 / 4. Across different names with the same digit, mean cosine was 0.893 / 0.417 / 0.803. For the same name across digits it was 0.716 / 0.848 / 0.184. A name-conditioned ridge probe trained on development grids recovered 417 / 1177 / 703 of 1,280 held-out digits from the loaded pre-question bank. Shuffled labels gave 324 / 340 / 276. Correct predictions by the native model were 312 / 899 / 514. An external linear probe provides privileged read access and does not demonstrate native recall.

At the first-layer gate, Pearson correlations with pre-write query energy were -0.051 / -0.015 / -0.467 over 6,400 digit observations per seed. Zeroing the bank at fixed local inputs leaves the gate identical; the layer-one gate has no incoming bank-state connection. Occupancy can still change the size of the native innovation. When explicit read-energy attenuation with coefficient 0.5 was applied throughout the two later records, earlier/later/all-eight counts were 132 / 134 / 33 versus native 61 / 189 / 21 and matched average attenuation 128 / 132 / 30. At all four energy settings, the paired within-grid bootstrap intervals for the all-eight difference relative to mean attenuation included zero.

Thirty-six training fits comprise 24 screening fits (32 steps) and 12 longer fits (128 steps). Strict counts per 960 held episodes:

| margin coefficient | early decoder freeze | clean | loaded | later people, joint panel | all eight |
|---:|---|---:|---:|---:|---:|
| 0 | no | 239 | 94 | 249 | 34 |
| 0.2 | no | 196 | 83 | 261 | 37 |
| 0 | yes | 208 | 80 | 255 | 35 |
| 0.2 | yes | 223 | 99 | 254 | 46 |

With freezing, the paired margin effect was +19 loaded (grid-bootstrap interval +10 to +30) and +11 all-eight (+4 to +19). All-eight gains by seed were 0 / 10 / 1. The result is conditional on these seeds. On the established unseen-name panel the two freeze arms both scored 8, and on the established unseen-source pair they scored 8 without and 6 with the penalty. The previous quarter-update model had 367 clean and 115 loaded on the same established panels. The new training interaction is informative but does not justify replacing that model.

On the independent 018 joint panel with distinct later values, the strict counts (familiar, fresh names, fresh sources, both fresh) were [45, 0, 19, 0] for freeze alone and [52, 0, 21, 0] for freeze plus margin, each out of 960.
