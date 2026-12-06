# COG-EFFICIENCY-002 measured CPU results

Run kind: **primary**. CPU FP32, B=1, two intra-op threads; original checkpoints; no retraining.

Verified 840 timed rows, 26,880 timed decode calls, 21 checkpoint gates and 84 context gates.
Maximum optimized-versus-original 32-token continuation logit absolute error: **9.53674316e-06** (unchanged tolerance 2e-4). Compaction-only exact: **True**. Exact 32-token greedy agreement: **48 candidate/context cases**.

## 1,024-token comparison

| Entry | Full prefill ms | Chunk-256 prefill ms | Decode ms/token | Decode p95 ms | Prefill backing KiB | One-decode backing KiB |
|---|---:|---:|---:|---:|---:|---:|
| liquid-original | 78.738 | 108.184 | 4.5813 | 7.3045 | 2726.625 | 306.750 |
| liquid-compact | 70.227 | 95.606 | 4.6730 | 6.4094 | 304.500 | 304.500 |
| liquid-recurrence | 69.114 | 100.683 | 4.5097 | 7.9789 | 304.500 | 304.500 |
| liquid-conv | 69.508 | 92.748 | 3.9393 | 5.2428 | 304.500 | 304.500 |
| liquid-combined | 73.062 | 102.586 | 3.4609 | 4.7555 | 304.500 | 304.500 |
| gru-original | 169.817 | 179.630 | 1.6615 | 2.8707 | 4.500 | 4.500 |
| gqa-original | 75.865 | 102.714 | 4.8364 | 6.5654 | 4608.000 | 4612.500 |

## Paired decode ratios

Each row pairs the median of each 32-token decode trajectory within identical seed/context/repetition blocks. This differs from dividing the pooled medians above. The intervals resample blocks within fixed seeds; they do not establish portability.

| Context | Numerator / denominator | Median ratio | Descriptive 95% interval |
|---:|---|---:|---:|
| 128 | liquid-original / liquid-compact | 0.968 | 0.947–0.996 |
| 128 | liquid-original / liquid-recurrence | 1.028 | 0.999–1.077 |
| 128 | liquid-original / liquid-conv | 1.219 | 1.194–1.248 |
| 128 | liquid-original / liquid-combined | 1.302 | 1.247–1.351 |
| 128 | liquid-original / gru-original | 2.727 | 2.530–2.964 |
| 128 | liquid-combined / gru-original | 2.105 | 2.014–2.230 |
| 128 | liquid-combined / gqa-original | 0.958 | 0.929–1.030 |
| 256 | liquid-original / liquid-compact | 0.968 | 0.915–1.010 |
| 256 | liquid-original / liquid-recurrence | 1.055 | 1.031–1.108 |
| 256 | liquid-original / liquid-conv | 1.205 | 1.130–1.262 |
| 256 | liquid-original / liquid-combined | 1.322 | 1.297–1.347 |
| 256 | liquid-original / gru-original | 2.909 | 2.734–2.993 |
| 256 | liquid-combined / gru-original | 2.184 | 2.047–2.281 |
| 256 | liquid-combined / gqa-original | 0.956 | 0.890–0.970 |
| 1024 | liquid-original / liquid-compact | 0.993 | 0.923–1.032 |
| 1024 | liquid-original / liquid-recurrence | 1.008 | 0.940–1.057 |
| 1024 | liquid-original / liquid-conv | 1.147 | 1.115–1.244 |
| 1024 | liquid-original / liquid-combined | 1.343 | 1.271–1.366 |
| 1024 | liquid-original / gru-original | 2.827 | 2.619–2.954 |
| 1024 | liquid-combined / gru-original | 2.095 | 1.963–2.195 |
| 1024 | liquid-combined / gqa-original | 0.738 | 0.688–0.793 |
| 4096 | liquid-original / liquid-compact | 0.981 | 0.954–1.016 |
| 4096 | liquid-original / liquid-recurrence | 1.014 | 0.973–1.072 |
| 4096 | liquid-original / liquid-conv | 1.194 | 1.111–1.269 |
| 4096 | liquid-original / liquid-combined | 1.282 | 1.189–1.432 |
| 4096 | liquid-original / gru-original | 2.726 | 2.658–3.048 |
| 4096 | liquid-combined / gru-original | 2.221 | 2.147–2.386 |
| 4096 | liquid-combined / gqa-original | 0.473 | 0.459–0.513 |

## Scope

The optimized COG arm is the Liquid-style hybrid (six convolutions, three COG memories, three sliding-attention layers). These timings do not characterize every COG architecture.

Compaction and all per-call specialization costs are included. Preparation is reported separately in construction_ms.json. Storage figures count logical tensor leaves and deduplicated retained backing allocations using the original diagnostics. They are not process RSS, allocator reservation, peak working memory, or energy.

GPU execution and energy consumption were not tested. No new task quality, training speed, larger-model, production-kernel, or long-context comprehension claim follows. Contexts over256 are outside the original training window.

The original COG-EFFICIENCY-001 files remain byte-for-byte unchanged. This is a same-host fresh comparison and does not divide new timings by historical timings. All raw rows, hashes, gates and exploratory runs are retained.
