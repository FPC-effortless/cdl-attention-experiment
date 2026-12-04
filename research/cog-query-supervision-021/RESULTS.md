# COG-QUERY-SUPERVISION-021: complete matrix

All 36 terminal fit receipts passed matrix, exposure, pairing, checkpoint-hash and outcome-consistency checks. This table is a bounded synthetic query-decomposition result; independent result review remains a separate record.

Each cell below is the mean percentage of complete counterfactual families across all three seeds. A complete family requires both ordered answers correct in every one of its five views. Each seed contributes 256 families per panel.

## Accuracy across all panels

| Family | Labels | 8 seen | 8 pairs | 8 layouts | 8 joint | 16 seen | 16 pairs | 16 layouts | 16 joint | Near gate, all seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| cog | 0% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | FAIL |
| cog | 5% | 53.12% | 42.58% | 53.52% | 42.19% | 16.02% | 11.98% | 19.53% | 11.20% | FAIL |
| cog | 100% | 84.77% | 72.92% | 84.38% | 70.96% | 46.35% | 28.39% | 41.41% | 29.82% | FAIL |
| delta | 0% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | FAIL |
| delta | 5% | 31.25% | 27.47% | 32.94% | 25.13% | 9.38% | 7.42% | 8.85% | 6.90% | FAIL |
| delta | 100% | 86.46% | 68.10% | 85.29% | 68.36% | 42.84% | 26.04% | 42.97% | 30.34% | FAIL |
| gru | 0% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | FAIL |
| gru | 5% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | FAIL |
| gru | 100% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | FAIL |
| attention | 0% | 72.66% | 18.23% | 68.49% | 19.79% | 60.55% | 18.75% | 58.59% | 14.71% | FAIL |
| attention | 5% | 99.87% | 89.06% | 100.00% | 90.49% | 100.00% | 86.46% | 99.74% | 84.11% | PASS |
| attention | 100% | 100.00% | 99.87% | 100.00% | 99.74% | 100.00% | 99.87% | 100.00% | 99.61% | PASS |

The near competence gate requires at least 251/256 complete families in each seed. A numerical lead over a reference that fails competence does not establish architectural superiority.

## Every seed

| Family | Labels | Seed | 8_test_seen | 8_test_held_pairs | 8_test_held_layouts | 8_test_joint | 16_test_seen | 16_test_held_pairs | 16_test_held_layouts | 16_test_joint |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cog | 0% | 10007 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 |
| cog | 0% | 10009 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 |
| cog | 0% | 10037 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 |
| cog | 5% | 10007 | 169/256 | 130/256 | 173/256 | 134/256 | 51/256 | 39/256 | 75/256 | 43/256 |
| cog | 5% | 10009 | 126/256 | 93/256 | 132/256 | 91/256 | 40/256 | 35/256 | 43/256 | 29/256 |
| cog | 5% | 10037 | 113/256 | 104/256 | 106/256 | 99/256 | 32/256 | 18/256 | 32/256 | 14/256 |
| cog | 100% | 10007 | 221/256 | 203/256 | 220/256 | 207/256 | 124/256 | 90/256 | 93/256 | 91/256 |
| cog | 100% | 10009 | 214/256 | 188/256 | 223/256 | 181/256 | 113/256 | 66/256 | 109/256 | 72/256 |
| cog | 100% | 10037 | 216/256 | 169/256 | 205/256 | 157/256 | 119/256 | 62/256 | 116/256 | 66/256 |
| delta | 0% | 10007 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 |
| delta | 0% | 10009 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 |
| delta | 0% | 10037 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 |
| delta | 5% | 10007 | 138/256 | 113/256 | 143/256 | 107/256 | 43/256 | 37/256 | 36/256 | 27/256 |
| delta | 5% | 10009 | 4/256 | 8/256 | 6/256 | 3/256 | 0/256 | 1/256 | 0/256 | 1/256 |
| delta | 5% | 10037 | 98/256 | 90/256 | 104/256 | 83/256 | 29/256 | 19/256 | 32/256 | 25/256 |
| delta | 100% | 10007 | 229/256 | 168/256 | 213/256 | 170/256 | 108/256 | 54/256 | 98/256 | 74/256 |
| delta | 100% | 10009 | 208/256 | 161/256 | 210/256 | 180/256 | 97/256 | 64/256 | 100/256 | 64/256 |
| delta | 100% | 10037 | 227/256 | 194/256 | 232/256 | 175/256 | 124/256 | 82/256 | 132/256 | 95/256 |
| gru | 0% | 10007 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 |
| gru | 0% | 10009 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 |
| gru | 0% | 10037 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 |
| gru | 5% | 10007 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 |
| gru | 5% | 10009 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 |
| gru | 5% | 10037 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 |
| gru | 100% | 10007 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 |
| gru | 100% | 10009 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 |
| gru | 100% | 10037 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 | 0/256 |
| attention | 0% | 10007 | 170/256 | 26/256 | 164/256 | 35/256 | 153/256 | 39/256 | 126/256 | 28/256 |
| attention | 0% | 10009 | 202/256 | 82/256 | 192/256 | 72/256 | 163/256 | 69/256 | 171/256 | 60/256 |
| attention | 0% | 10037 | 186/256 | 32/256 | 170/256 | 45/256 | 149/256 | 36/256 | 153/256 | 25/256 |
| attention | 5% | 10007 | 255/256 | 254/256 | 256/256 | 256/256 | 256/256 | 254/256 | 254/256 | 253/256 |
| attention | 5% | 10009 | 256/256 | 250/256 | 256/256 | 250/256 | 256/256 | 241/256 | 256/256 | 239/256 |
| attention | 5% | 10037 | 256/256 | 180/256 | 256/256 | 189/256 | 256/256 | 169/256 | 256/256 | 154/256 |
| attention | 100% | 10007 | 256/256 | 256/256 | 256/256 | 256/256 | 256/256 | 256/256 | 256/256 | 256/256 |
| attention | 100% | 10009 | 256/256 | 256/256 | 256/256 | 255/256 | 256/256 | 256/256 | 256/256 | 255/256 |
| attention | 100% | 10037 | 256/256 | 255/256 | 256/256 | 255/256 | 256/256 | 255/256 | 256/256 | 254/256 |

## Training and warm request cost

Training wall time is the mean per fit across three seeds and includes the training loop and its data handling. Inference values are means across the three seed-specific medians, at eight records and batch one. They exclude data generation and auxiliary support-head evaluation; they are compound-query timings, not token decoding.

| Family | Labels | Total parameters | Inference-active parameters | Mean training wall seconds per fit | Prefill ms | Cached query/answer ms | Whole request ms | State backing bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cog | 0% | 24012 | 24012 | 134.991 | 10.47245 | 4.30157 | 14.58678 | 640 |
| cog | 5% | 24012 | 24012 | 134.896 | 10.59927 | 4.34109 | 15.01938 | 640 |
| cog | 100% | 24012 | 24012 | 137.813 | 10.61346 | 4.35929 | 15.07528 | 640 |
| delta | 0% | 24029 | 24029 | 105.940 | 7.35070 | 3.76213 | 11.18776 | 512 |
| delta | 5% | 24029 | 24029 | 106.675 | 7.29026 | 3.71628 | 11.03493 | 512 |
| delta | 100% | 24029 | 24029 | 106.100 | 7.46326 | 4.59254 | 12.22088 | 512 |
| gru | 0% | 23984 | 22400 | 44.164 | 0.43834 | 2.26695 | 2.65626 | 128 |
| gru | 5% | 23984 | 22400 | 46.094 | 0.43386 | 2.30527 | 2.66048 | 128 |
| gru | 100% | 23984 | 22400 | 45.987 | 0.43268 | 2.20198 | 2.61727 | 128 |
| attention | 0% | 23970 | 23970 | 42.032 | 0.55845 | 2.54198 | 3.05101 | 640 |
| attention | 5% | 23970 | 23970 | 44.156 | 0.56680 | 2.63907 | 3.11093 | 640 |
| attention | 100% | 23970 | 23970 | 44.655 | 0.55446 | 2.56352 | 3.29408 | 640 |

All 8/16-record and batch-1/32 profiles, serialization sizes, save and restore measurements are retained in `MEASUREMENTS.csv`; raw timing samples remain in each fit receipt.

## Supervision differences

The following COG contrasts use paired seeds and base families. Values are percentage-point differences with exploratory 95% hierarchical bootstrap intervals; the three seeds and multiple comparisons limit inference.

| Labels | Reference labels | Panel | Difference (percentage points) | 95% interval |
|---:|---:|---|---:|---|
| 5% | 0% | 16_test_held_layouts | +19.53 | [+12.37, +28.91] |
| 5% | 0% | 16_test_held_pairs | +11.98 | [+7.03, +16.41] |
| 5% | 0% | 16_test_joint | +11.20 | [+5.60, +17.06] |
| 5% | 0% | 16_test_seen | +16.02 | [+11.98, +20.70] |
| 5% | 0% | 8_test_held_layouts | +53.52 | [+41.67, +67.06] |
| 5% | 0% | 8_test_held_pairs | +42.58 | [+35.41, +50.65] |
| 5% | 0% | 8_test_joint | +42.19 | [+34.24, +51.70] |
| 5% | 0% | 8_test_seen | +53.12 | [+43.36, +65.24] |
| 100% | 5% | 16_test_held_layouts | +21.88 | [+7.42, +33.20] |
| 100% | 5% | 16_test_held_pairs | +16.41 | [+11.32, +21.75] |
| 100% | 5% | 16_test_joint | +18.62 | [+14.58, +22.79] |
| 100% | 5% | 16_test_seen | +30.34 | [+25.26, +35.81] |
| 100% | 5% | 8_test_held_layouts | +30.86 | [+19.14, +40.36] |
| 100% | 5% | 8_test_held_pairs | +30.34 | [+23.05, +37.24] |
| 100% | 5% | 8_test_joint | +28.78 | [+21.48, +36.33] |
| 100% | 5% | 8_test_seen | +31.64 | [+20.83, +40.89] |
| 100% | 0% | 16_test_held_layouts | +41.41 | [+35.68, +46.49] |
| 100% | 0% | 16_test_held_pairs | +28.39 | [+22.92, +35.29] |
| 100% | 0% | 16_test_joint | +29.82 | [+24.48, +35.81] |
| 100% | 0% | 16_test_seen | +46.35 | [+42.45, +50.52] |
| 100% | 0% | 8_test_held_layouts | +84.38 | [+79.82, +88.28] |
| 100% | 0% | 8_test_held_pairs | +72.92 | [+65.89, +79.43] |
| 100% | 0% | 8_test_joint | +70.96 | [+61.07, +80.73] |
| 100% | 0% | 8_test_seen | +84.77 | [+81.90, +87.50] |

`SUMMARY.json` retains every within-family supervision contrast and every matched COG-versus-delta/GRU/attention contrast on all eight panels. No favorable seed or panel is selected for the summary.

## Limits

Prefixes are packed records, and all query tokens occur during training. These results do not measure general language modeling, novel-alphabet parsing, hardware energy, or full Mamba/BDH comparisons. Total trainable capacity is matched; GRU includes 1,584 auxiliary-only parameters. The trainer's restored replay checks complete/base outcome arrays and counters; the persistence benchmark separately verifies exact continuation logits on its measurement batches. Independent full checkpoint reevaluation and remote archive custody must be assessed in their own receipts.
