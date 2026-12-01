# COG-EFFICIENCY-001: measured reference CPU inference

Correctness gates passed: 21/21 trained checkpoints.

## Training evidence

| Arm | Mean held-out NLL | Observed train seconds | Correctness seeds |
|---|---:|---:|---|
| liquid | 2.961409 | 5134.0 | [17, 29, 43] |
| free | 2.988098 | 6097.7 | [17, 29, 43] |
| lfm | 2.971486 | 4067.5 | [17, 29, 43] |
| native | 2.976489 | 7129.7 | [17, 29, 43] |
| unified | 2.980424 | 11461.3 | [17, 29, 43] |
| gqa | 3.062640 | 4838.3 | [17, 29, 43] |
| gru | 2.964161 | 12161.7 | [17, 29, 43] |

Training durations came from different hosted runners and are not controlled timing.

## Inference

Medians over all three seeds and ten measured repetitions per seed; B=1, CPU FP32, two PyTorch threads. Both prefills use the unchanged API, including full vocabulary projection at every input position.

### 128 input tokens

| Arm | Equivalent inference qualified | Full prefill ms | Chunk-256 prefill ms | Decode ms/token | Decode p95 ms | State logical KiB | State backing KiB | Post-exec process peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| liquid | True | 13.677 | 13.237 | 4.012 | 5.449 | 161.62 | 567.75 | 255.10 |
| free | True | 16.965 | 16.151 | 4.638 | 6.215 | 21.75 | 546.00 | 253.11 |
| lfm | True | 10.323 | 9.807 | 3.420 | 4.805 | 301.50 | 589.50 | 253.11 |
| native | True | 22.854 | 22.485 | 5.615 | 7.615 | 16.50 | 489.00 | 247.57 |
| unified | True | 30.767 | 29.544 | 8.011 | 10.140 | 17.25 | 537.00 | 248.85 |
| gqa | True | 10.116 | 9.654 | 3.162 | 4.185 | 576.00 | 576.00 | 246.63 |
| gru | True | 23.293 | 22.566 | 1.463 | 2.182 | 4.50 | 4.50 | 244.84 |

### 256 input tokens

| Arm | Equivalent inference qualified | Full prefill ms | Chunk-256 prefill ms | Decode ms/token | Decode p95 ms | State logical KiB | State backing KiB | Post-exec process peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| liquid | True | 21.055 | 21.472 | 4.234 | 5.982 | 304.50 | 998.62 | 255.27 |
| free | True | 25.171 | 24.961 | 4.471 | 5.696 | 21.75 | 834.00 | 253.22 |
| lfm | True | 16.430 | 16.286 | 3.700 | 5.032 | 588.38 | 1164.38 | 256.51 |
| native | True | 36.472 | 35.273 | 5.599 | 7.486 | 16.50 | 489.00 | 251.11 |
| unified | True | 50.179 | 50.314 | 8.107 | 10.495 | 17.25 | 537.00 | 248.89 |
| gqa | True | 17.477 | 18.149 | 3.605 | 4.864 | 1152.00 | 1152.00 | 249.54 |
| gru | True | 42.332 | 42.341 | 1.476 | 2.212 | 4.50 | 4.50 | 248.22 |

### 1024 input tokens

| Arm | Equivalent inference qualified | Full prefill ms | Chunk-256 prefill ms | Decode ms/token | Decode p95 ms | State logical KiB | State backing KiB | Post-exec process peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| liquid | True | 68.025 | 90.262 | 4.109 | 5.745 | 304.50 | 2726.62 | 270.85 |
| free | True | 73.754 | 103.491 | 4.466 | 5.986 | 21.75 | 2562.00 | 268.92 |
| lfm | True | 55.720 | 77.134 | 3.789 | 5.548 | 1452.38 | 3756.38 | 268.80 |
| native | True | 110.591 | 146.609 | 5.503 | 7.110 | 16.50 | 489.00 | 263.32 |
| unified | True | 157.061 | 199.752 | 7.965 | 10.221 | 17.25 | 537.00 | 264.81 |
| gqa | True | 71.044 | 99.252 | 4.002 | 5.652 | 4608.00 | 4608.00 | 263.04 |
| gru | True | 160.231 | 179.069 | 1.481 | 2.282 | 4.50 | 4.50 | 260.82 |

### 4096 input tokens

| Arm | Equivalent inference qualified | Full prefill ms | Chunk-256 prefill ms | Decode ms/token | Decode p95 ms | State logical KiB | State backing KiB | Post-exec process peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| liquid | True | 308.053 | 385.606 | 4.401 | 5.822 | 304.50 | 9638.62 | 338.48 |
| free | True | 329.638 | 425.099 | 4.697 | 6.435 | 21.75 | 9474.00 | 329.02 |
| lfm | True | 349.903 | 466.217 | 4.821 | 7.256 | 4908.38 | 14124.38 | 353.06 |
| native | True | 481.660 | 632.429 | 5.693 | 7.966 | 16.50 | 489.00 | 311.50 |
| unified | True | 684.277 | 845.684 | 8.079 | 10.703 | 17.25 | 537.00 | 312.92 |
| gqa | True | 667.827 | 876.220 | 6.886 | 9.325 | 18432.00 | 18432.00 | 354.60 |
| gru | True | 730.626 | 706.683 | 1.482 | 2.301 | 4.50 | 4.50 | 323.28 |

## Limits

- CPU eager reference implementation at Nano scale; no GPU, quantized or production-kernel inference claim.
- Original English TinyStories validation quality; no Nigerian language, retrieval or reasoning qualification.
- Contexts above training horizon measure systems extrapolation only.
- Empirical p95 uses correlated repeated measurements; it is not a confidence interval.
- Energy unmeasured. Runtime cannot substitute for joules.
- Training seconds are observational across hosted runners.
- Persistence is a session-state round trip and cached filesystem I/O, not a cold reboot or power-loss test.
- The original ru_maxrss was inherited across exec. A1 repeated only memory cases. Reported peak is the maximum observed approximate VmHWM or VmRSS across stages; frozen timings remain unchanged.

State backing storage is not process memory. Corrected post-exec peak includes interpreter, checkpoint/model loading, inference and persistence. See memory.json for original state values and memory_postexec.json for the A1 correction; inherited ru_maxrss values are retained but invalid for comparing architectures.

No universal architecture winner is selected. Timings for an unqualified equivalent-inference row remain diagnostic only.
