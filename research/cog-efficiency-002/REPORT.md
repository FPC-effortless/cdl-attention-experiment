# COG-EFFICIENCY-002 — measured CPU optimization result

**December 6, 2026**

The implemented CPU inference variant removes excessive retained backing allocations and reduces Liquid-style COG decode latency. It does **not** eliminate GRU's decode or state-size advantages.

At a 1,024-token prompt, fresh pooled median decode falls from **4.5813 to 3.4609 ms/token**, a **24.45% reduction**. GRU remains at **1.6615 ms/token**. The pooled COG/GRU ratio therefore moves from **2.757× to 2.083×**. The matched-block analysis gives **2.827× to 2.095×**; these are separately defined estimators, not contradictory measurements.

Retained state after that prompt falls from **2,726.625 to 304.5 KiB**, an **88.83% reduction**. At 4,096 prompt tokens it falls from **9,638.625 to 304.5 KiB**, a **96.84% reduction**. These are measured tensor backing allocations, not process RSS or energy consumption.

## 1. Source and experiment identity

The parent is [PR 160](https://github.com/FPC-effortless/cdl-attention-experiment/pull/160), pinned at `8ae1285541fbdfe58027883855599e3e59878ab9`. Its original training source is `e6db89219a1b18c2a03b49c1568bb4d7b5ba6dfc`, with checkpoint artifacts from [run 46564856445](https://github.com/FPC-effortless/cdl-attention-experiment/actions/runs/46564856445).

All **21 original checkpoint artifacts** and the shared corpus were recovered and hash-verified. This follow-up times **nine distinct trained checkpoints**: Liquid COG, GRU and GQA, each with seeds 17, 29, 43. The four additional COG runtime variants reuse the same three COG checkpoint weights. Thus **21 checkpoint gates** means seven runtime entries across three seeds; it does not mean 21 new fits. No retraining occurred.

The COG arm is the Nano **Liquid-style hybrid**, schedule `CCMSCMCSCMCS`: six convolution layers, three COG memory layers and three sliding-attention layers. It is not the attention-free Native COG arm. All models retain the original approximately 1.7M-parameter matched configurations and original 33,996,800-target training exposure per checkpoint.

Runtime: Python 3.12.16, PyTorch 2.10.0+cpu, NumPy 2.3.5, AMD EPYC 9V74 CPU, FP32, batch 1, two intra-op threads and one inter-op thread. The original study used the same CPU model and PyTorch version, but all optimization claims here use **fresh same-host comparisons**, never a new/historical timing ratio.

The full run completed in 632.57 seconds, including qualification. Its **840 measured rows** contain **26,880 individual decode timings**. Each seed/context block has two warmups and ten measured repetitions; model order is shuffled within paired blocks. Inputs, all-position vocabulary projection, 32 teacher-forced decode steps and chunk-256 prefill follow the parent workload.

## 2. What caused the excessive retained state

The code returned views into larger allocations:

1. **Convolution history.** `z[:, -6:].contiguous()` can already be contiguous for batch 1, so it may retain the whole prompt buffer. PyTorch's [documented behavior](https://docs.pytorch.org/docs/2.10/generated/torch.Tensor.contiguous.html) permits that no-copy return.
2. **Scan endpoint state.** `y[:, -1]` can retain the full final 64-position block even though only the final state is needed.

Measured decomposition after a 1,024-token prompt:

| Component | Logical state | Original backing | Compact backing |
|---|---:|---:|---:|
| Six convolution histories | 13.5 KiB | 2,317.5 KiB | 13.5 KiB |
| Three COG memory blocks | 4.125 KiB | 122.25 KiB | 4.125 KiB |
| Three sliding-attention caches | 286.875 KiB | 286.875 KiB | 286.875 KiB |
| **Total** | **304.5 KiB** | **2,726.625 KiB** | **304.5 KiB** |

The new runtime uses the original **`compact_clone`** inside its forward call; the benchmark uses the original **`storage_stats`** outside timing to verify actual retained backing allocations. Cloning is charged to inference latency.

This retention defect mostly disappears in the original implementation after one decode token. Original storage then becomes 306.75 KiB; the optimized variant holds 304.5 KiB, only 0.73% less at that stage. Consequently the large prefill storage reduction is **not** the explanation for the 24.45% steady decode improvement.

The measured prefill session file at 1,024 tokens shrinks from **2,798,116 to 317,796 bytes**, with exact restore continuation. No claim of lower filesystem latency, cold-start latency or whole-process peak memory is made.

## 3. Implemented inference changes

`optimized_runtime.py` adds four isolated, opt-in variants. It leaves the original source, training code and controls unchanged.

| Variant | Implementation |
|---|---|
| `compact` | Original arithmetic; compact copies of returned state |
| `recurrence` | Compaction plus direct one-token scan/delta updates |
| `conv` | Compaction plus direct one-token depthwise convolution |
| `combined` | Compaction and both one-token specializations |

For one token, the affine scan needs no prefix-combination loop. The delta update's 1×1 unit-triangular solve returns its right-hand side; the specialized code preserves the original FP32 casts and old-state read/update order. For convolution, the new path directly reduces the seven cached/current values against the original depthwise weights. Its different reduction order can cause small FP32 differences, so it must pass the unchanged absolute 2e-4 gate.

Full and multi-token computation keep the original arithmetic. Routing keeps the original softmax and hard selection. The implementation makes a private model copy with the same checkpoint keys and parameter values; it does not globally monkeypatch the model or create stale packed-weight caches. Guards require evaluation mode, disabled gradients, CPU and FP32.

The instrumented 31-token profile confirms removal of **186 general depthwise convolution calls** and **93 triangular solves** from the combined decode path. There are still **2,635 `aten::mm` calls**, or 85 per token, versus 49 per token in GRU. Three local-attention blocks also remain per COG token. These counts identify remaining work; profiler elapsed times are not used as benchmark latency.

## 4. Fresh latency results

### 1,024-token prompt

Pooled medians; decode p95 is an empirical description of this run, not a production service guarantee.

| Runtime | Full prefill ms | Chunk-256 prefill ms | Decode ms/token | Decode p95 ms |
|---|---:|---:|---:|---:|
| COG unchanged | 78.738 | 108.184 | 4.5813 | 7.3045 |
| COG compact only | 70.227 | 95.606 | 4.6730 | 6.4094 |
| COG compact + recurrence | 69.114 | 100.683 | 4.5097 | 7.9789 |
| COG compact + convolution | 69.508 | 92.748 | 3.9393 | 5.2428 |
| **COG combined** | **73.062** | **102.586** | **3.4609** | **4.7555** |
| GRU unchanged | 169.817 | 179.630 | 1.6615 | 2.8707 |
| GQA attention unchanged | 75.865 | 102.714 | 4.8364 | 6.5654 |

The matched-block original/combined decode speed ratio is **1.3429×**, with a descriptive 95% bootstrap interval **1.2713–1.3665×**. Each block ratio pairs the median of its 32 individual token timings within the same seed/context/repetition. The interval resamples blocks within each fixed training seed; it does not establish hardware portability or population-level uncertainty.

The ablations limit the causal conclusion:

- **Compaction alone:** paired speed ratio 0.9930×, interval 0.9231–1.0320×. No reliable decode benefit; pooled median latency is slightly higher.
- **Recurrence alone with compaction:** 1.0077×, interval 0.9404–1.0573×. No clear isolated decode benefit in this run.
- **Convolution with compaction:** 1.1468×, interval 1.1155–1.2440×. This supplies the clearest isolated speed improvement.
- **Combined:** 1.3429×. It improves decode across all three seeds; per-seed paired ratios are 1.3624×, 1.3521× and 1.2355×.

**A prefill improvement over unchanged COG is not established.** Although pooled medians differ, the paired full-prefill original/combined ratio is 1.0073× with interval 0.9343–1.0923×. The implementation retains the original multi-token arithmetic and should be described as a state-retention/decode improvement. It preserves COG's substantial measured prefill advantage over GRU.

### All four prompt lengths

| Prompt tokens | Original COG decode | Optimized COG decode | Latency reduction | GRU decode | GQA decode |
|---:|---:|---:|---:|---:|---:|
| 128 | 5.1569 ms | 3.8839 ms | 24.69% | 1.8439 ms | 4.0400 ms |
| 256 | 5.0283 ms | 3.8413 ms | 23.61% | 1.7360 ms | 4.0272 ms |
| 1,024 | 4.5813 ms | 3.4609 ms | 24.45% | 1.6615 ms | 4.8364 ms |
| 4,096 | 4.8002 ms | 3.6637 ms | 23.68% | 1.6773 ms | 7.3588 ms |

Absolute timings vary across blocks and contexts; the interleaved matched comparison is the appropriate evidence for the implementation change. These measurements do not imply that longer prompts intrinsically make fixed-state decode faster.

## 5. Storage results and the remaining architectural gap

| Prompt tokens | Original COG backing after prefill | Compact backing | Reduction |
|---:|---:|---:|---:|
| 128 | 567.75 KiB | 161.625 KiB | 71.53% |
| 256 | 998.625 KiB | 304.5 KiB | 69.51% |
| 1,024 | 2,726.625 KiB | 304.5 KiB | 88.83% |
| 4,096 | 9,638.625 KiB | 304.5 KiB | 96.84% |

Once the window is full, **94.2%** of COG's compact state is local-attention KV. The 304.5 KiB compact total still exceeds GRU's 4.5 KiB by **67.67×**. Closing that state-size gap requires an architectural change, beyond inference compaction.

The full-attention control retains 4,608 KiB at 1,024 tokens and 18,432 KiB at 4,096 tokens. Optimized COG therefore has substantially smaller state than this full-attention control, while GRU remains much smaller than COG.

## 6. Qualification and evidence integrity

All required checks passed without widening tolerances:

- **21/21 runtime/checkpoint gates** across the nine distinct trained checkpoints.
- **84/84 runtime/context gates** across seeds 17, 29, 43 and contexts 128, 256, 1024, 4096.
- **48/48 candidate/context greedy continuations** matched the original 32 generated tokens exactly.
- Compact-only and recurrence-only matched original logits and states **bit-for-bit in all 12 context/seed cases per variant**.
- Convolution and combined variants had maximum 32-token continuation logit error **9.5367431640625e-6** and maximum final-state error **1.9073486328125e-6**.
- Grouped and one-token save/restore checks were exact. Full/chunked continuation, cross-runtime state handoff, caller-state preservation and compact allocation checks passed.
- Four original diagnostic unit tests and four new runtime regression test methods passed. New regression coverage includes 40 batch/length/variant cases and 320 paired decode checks.

The original **32 source/evidence files remain byte-for-byte unchanged**. The new raw timing SHA-256 is `05b97272bec3546d270f7c212f3baa6061768bdcb33cc5c5f22cf8e32ab4442e`. Original archive and timing hashes remain the values published in PR 160. Source snapshots, exploratory smoke results, all raw primary records, environment metadata and artifact receipts are retained with the report.

See [AUDIT.md](AUDIT.md) for the independent source and raw-evidence audit, [README.md](README.md) for reproduction, [DESIGN.md](DESIGN.md) for operation-level reasoning, and [results/primary/RESULTS.md](results/primary/RESULTS.md) for mechanically generated tables. The evidence ZIP contains source/results and the original evidence archive; checkpoint weights and corpus remain separate authenticated dependencies in the original training artifacts.

## 7. Decision and claim boundaries

Use the **combined variant as the qualified opt-in CPU inference candidate** for this Liquid Nano configuration. Keep unchanged COG, GRU and attention as benchmark controls. The measured improvement is useful, but GRU still wins decode latency and compact state size in this setting.

This campaign does not measure GPU execution, watts, joules, battery life, process RSS, peak allocator memory, training speed or new dataset-level quality. Contexts above 256 are systems extrapolation outside the training window. CPU latency and state-storage reductions do not establish GPU or energy benefits, nor general superiority of COG over GRU or attention.
