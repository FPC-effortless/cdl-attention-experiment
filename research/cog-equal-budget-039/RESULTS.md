# COG-039 results

Both small models have 18 passes and 7.2 million scored targets. COG has 0.86% more parameters.

| Seed | COG audit | GQA audit | COG fresh | GQA fresh |
|---|---:|---:|---:|---:|
| 9503 | 99.80% | 95.27% | 99.90% | 94.33% |
| 9517 | 90.03% | 98.90% | 90.37% | 99.27% |
| 9533 | 93.27% | 98.93% | 92.20% | 98.67% |

audit COG minus GQA paired families out of 9,000 is -300, with conditional paired 95% world interval [-349.0, -251.375].

fresh COG minus GQA paired families out of 9,000 is -294, with conditional paired 95% world interval [-345.0, -243.0].

## Frozen byte model

All counts use 11,520 questions. Owner-key replacements use oracle identities and the original assertion key, including before any revision.

| Intervention | Correct | Repaired | Broken |
|---|---:|---:|---:|
| native | 8560 | 0 | 0 |
| L1_owner_key | 9190 | 1077 | 447 |
| L1_negative_key | 296 | 277 | 8541 |
| L1_zero_read | 2962 | 619 | 6217 |
| L1_double_read | 8575 | 145 | 130 |
| L2_owner_key | 8547 | 33 | 46 |
| L2_negative_key | 8567 | 36 | 29 |
| L2_zero_read | 8561 | 33 | 32 |
| L2_double_read | 8557 | 28 | 31 |

## Autonomous alignment training

| Weight | Primary correct | Other-current | Absent | Reversals | Strict worlds |
|---|---:|---:|---:|---:|---:|
| 0.0 | 8387 | 2061 | 518 | 599 | 84 |
| 0.1 | 8468 | 2091 | 418 | 601 | 89 |
| 1.0 | 8793 | 2105 | 180 | 576 | 114 |

The six large checkpoints passed hash, native-prediction, expansion and streaming preflight checks. Their full continuation awaits the requested compute choice. The code is supplied in large.py.
