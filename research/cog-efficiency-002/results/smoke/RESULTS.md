# COG-EFFICIENCY-002 measured CPU results

Run kind: **exploratory_smoke_not_primary**. CPU FP32, B=1, two intra-op threads; original checkpoints; no retraining.

Verified 28 timed rows, 896 timed decode calls, 7 checkpoint gates and 14 context gates.
Maximum optimized-versus-original 32-token continuation logit absolute error: **6.43730164e-06** (unchanged tolerance 2e-4). Compaction-only exact: **True**. Exact 32-token greedy agreement: **8 candidate/context cases**.

## 1,024-token comparison

| Entry | Full prefill ms | Chunk-256 prefill ms | Decode ms/token | Decode p95 ms | Prefill backing KiB | One-decode backing KiB |
|---|---:|---:|---:|---:|---:|---:|
| liquid-original | 64.041 | 83.066 | 3.9645 | 4.4780 | 2726.625 | 306.750 |
| liquid-compact | 61.670 | 108.521 | 4.2112 | 4.8681 | 304.500 | 304.500 |
| liquid-recurrence | 63.309 | 81.435 | 3.9300 | 4.8248 | 304.500 | 304.500 |
| liquid-conv | 72.459 | 85.022 | 3.5980 | 4.4205 | 304.500 | 304.500 |
| liquid-combined | 76.593 | 81.903 | 3.3143 | 4.0459 | 304.500 | 304.500 |
| gru-original | 162.090 | 165.865 | 1.5949 | 1.9454 | 4.500 | 4.500 |
| gqa-original | 76.163 | 99.475 | 3.8631 | 4.4254 | 4608.000 | 4612.500 |

## Paired decode ratios

Each row pairs the median of each 32-token decode trajectory within identical seed/context/repetition blocks. This differs from dividing the pooled medians above. The intervals resample blocks within fixed seeds; they do not establish portability.

| Context | Numerator / denominator | Median ratio | Descriptive 95% interval |
|---:|---|---:|---:|
| 128 | liquid-original / liquid-compact | 1.220 | 1.101–1.338 |
| 128 | liquid-original / liquid-recurrence | 1.207 | 1.171–1.244 |
| 128 | liquid-original / liquid-conv | 1.326 | 1.195–1.458 |
| 128 | liquid-original / liquid-combined | 1.254 | 1.157–1.350 |
| 128 | liquid-original / gru-original | 3.073 | 3.022–3.123 |
| 128 | liquid-combined / gru-original | 2.468 | 2.238–2.698 |
| 128 | liquid-combined / gqa-original | 1.272 | 1.237–1.307 |
| 1024 | liquid-original / liquid-compact | 0.934 | 0.932–0.936 |
| 1024 | liquid-original / liquid-recurrence | 1.007 | 0.995–1.019 |
| 1024 | liquid-original / liquid-conv | 1.110 | 1.049–1.171 |
| 1024 | liquid-original / liquid-combined | 1.194 | 1.173–1.215 |
| 1024 | liquid-original / gru-original | 2.503 | 2.375–2.631 |
| 1024 | liquid-combined / gru-original | 2.099 | 1.955–2.242 |
| 1024 | liquid-combined / gqa-original | 0.866 | 0.821–0.911 |

## Scope

The optimized COG arm is the Liquid-style hybrid (six convolutions, three COG memories, three sliding-attention layers). These timings do not characterize every COG architecture.

Compaction and all per-call specialization costs are included. Preparation is reported separately in construction_ms.json. Storage figures count logical tensor leaves and deduplicated retained backing allocations using the original diagnostics. They are not process RSS, allocator reservation, peak working memory, or energy.

GPU execution and energy consumption were not tested. No new task quality, training speed, larger-model, production-kernel, or long-context comprehension claim follows. Contexts over256 are outside the original training window.

The original COG-EFFICIENCY-001 files remain byte-for-byte unchanged. This is a same-host fresh comparison and does not divide new timings by historical timings. All raw rows, hashes, gates and exploratory runs are retained.
