# COG-037 copy fidelity and distractor writes

The original smaller COG often ranked the intended value above every competing value in the passage, even when its unrestricted vocabulary prediction was absent. The replay below tests whether unrelated writes caused this error directly. COG-033 and COG-035 use a separate four-digit task.

## Reserved retrieval audit

The original predictions were hash-checked. Counts below use 36,000 original-orientation queries per architecture and size.

| Width | Architecture | Errors | Absent predictions | Absent among errors | Absent among queries |
|---|---|---|---|---|---|
| 96 | HH | 2436 | 1862 | 76.44% | 5.17% |
| 96 | GQA | 688 | 70 | 10.17% | 0.19% |
| 448 | HH | 2930 | 2463 | 84.06% | 6.84% |
| 448 | GQA | 1434 | 12 | 0.84% | 0.03% |

## Direct distractor-write test

Each cell gives correct / absent predictions out of 1,536 queries on 384 fresh families. The zeroing interventions suppress only delta updates at specified input positions. The first-layer and second-layer recurrent states, discrete slot banks, local bytes, and query suffix are taken from the original sequence.

| Intervention | 9503 | 9517 | 9533 |
|---|---|---|---|
| native | 1491 / 36 | 1416 / 87 | 1407 / 107 |
| omit_other_value | 1525 / 9 | 1533 / 3 | 1421 / 106 |
| omit_other_key | 1491 / 36 | 1421 / 84 | 1328 / 166 |
| omit_later | 1512 / 21 | 1505 / 25 | 1264 / 214 |
| omit_earlier | 1499 / 32 | 1467 / 44 | 1369 / 148 |
| omit_other | 1526 / 9 | 1533 / 3 | 1270 / 244 |
| protect_query | 1516 / 17 | 1521 / 14 | 1177 / 285 |
| shuffled_query | 1495 / 34 | 1444 / 68 | 1410 / 104 |

On the separate 384-family archived audit replay, all 4,608 native predictions matched. Among native absent predictions, the correct token was already the top-scoring passage value in 31/34, 79/103, 77/97 cases by seed. Reranking is a diagnostic only. Replacing both delta matrices from the target-only donor recovered 1529, 1536, 1469 correct answers. Replacing just discrete slots left each native count unchanged. The full layer-specific intervention results are in summary.json.

## Byte-level factual revision

Across the same 11,520 answers per checkpoint family, the four categories below are mutually exclusive.

| Model | Correct | Other current value | Mentioned but inactive | Absent | Absent among errors |
|---|---|---|---|---|---|
| 033 | 6496 | 3361 | 954 | 709 | 14.11% |
| 035 | 8560 | 2093 | 538 | 329 | 11.11% |

## Optimization and memory dimensions

All short continuation arms start from the official nine-pass weights and optimizer moments and take 128 matched updates. Paired counts are out of 3,000 families per seed on a fresh panel. The frozen GQA row provides a reference at its original training budget. Seed 9503 fell below 90% on this new panel, so the original qualification applies only to the original audit.

| Arm | 9503 | 9517 | 9533 | Mean paired | Absent / 36,000 queries | Total errors |
|---|---|---|---|---|---|---|
| Native parent | 2640 | 2042 | 2236 | 76.87% | 1900 | 2459 |
| Rate .003, clip 1 | 2087 | 1508 | 1635 | 58.11% | 4616 | 5346 |
| Rate .0005, clip 1 | 2825 | 2353 | 2446 | 84.71% | 1182 | 1646 |
| Rate .0005, address 96 only | 2832 | 2354 | 2429 | 84.61% | 1213 | 1680 |
| Rate .0005, payload 32 only | 2851 | 2370 | 2457 | 85.31% | 1120 | 1590 |
| Rate .0005, address 96 and payload 32 | 2855 | 2363 | 2439 | 85.08% | 1165 | 1629 |
| Frozen GQA | 2688 | 2917 | 2922 | 94.74% | 62 | 711 |

The paired bootstrap holds seeds fixed and resamples 3,000 families. Compared with the matched low-rate baseline, the payload-only continuation gained 54/9,000 paired successes (95% interval +28 to +81), with 62 fewer absent predictions (interval 31 to 92 fewer). The contextual correction with normal / muted / sign-flipped outputs produced 967/968/968, 824/823/824, 832/832/831 paired successes, each out of 1,024. The signed gate did not explain the main improvement.

## One additional canonical training pass for seed 9517

Each arm consumes the same 100,000 original sequences once. The smaller-minibatch continuation results above and the full-pass results below are separate experiments. The fresh 3,000-family panel baseline for this seed is 2,042 paired successes. The original reused audit baseline is 2,085/3,000.

| Address / payload / LR | Fresh paired / 3,000 | Fresh absent / 12,000 | Fresh errors | Reused audit paired / 3,000 | Clipped updates / 782 |
|---|---|---|---|---|---|
| 24-8-0.003 | 2106 | 780 | 1085 | 2107 | 775 |
| 24-8-0.0005 | 2456 | 347 | 541 | 2466 | 55 |
| 96-32-0.0005 | 2504 | 307 | 500 | 2523 | 59 |

The effect of suppressing unrelated value writes is causal on the tested sequences. Those interventions cannot distinguish every possible decoder or key–value mechanism. Fixed seed comparisons and one extra pass do not estimate a 36-pass asymptote. See METHODS.md for the setup and reproduction commands.
