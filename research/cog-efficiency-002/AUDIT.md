# Independent audit: COG-EFFICIENCY-002

**Decision: PASS for the reported CPU inference and retained-tensor-storage findings within the frozen study scope.**

This review independently recomputed results from the raw primary timing rows and correctness/storage records, inspected the runtime and benchmark source, compared preserved source with Git blobs at the parent commit, and verified local checkpoint/artifact bytes. It did not launch another model or timing workload. The arithmetic below does not rely on importing the study aggregator.

## Evidence completeness and preservation

- Exactly **840 distinct timing rows**, **26,880 measured single-token decode calls**, and **120 complete interleaving blocks** match seven entries, three seeds, four contexts, and ten measured repetitions. Every block contains all seven entries and each order position exactly once. Timings are finite and positive. Inputs match across entries and match the original held-out token bytes.
- All **21 entry/checkpoint gates** and **84 context gates** pass; these represent **nine unique trained checkpoints**, with four additional inference variants of each Liquid COG checkpoint. All 21 historical trained artifacts were separately hash-verified; their weights, receipts, source hashes, corpus hashes, and complete 4,150-step/33,996,800-target training metrics agree.
- All **32 preserved parent files** match both the recorded SHA-256 manifest and the Git bytes at `8ae1285541fbdfe58027883855599e3e59878ab9`. The original evidence archive and enclosed original raw timings retain their original hashes.
- All **seven execution-source hashes** match both the current files and the saved primary source snapshots. The original model, training source, checks, and benchmark are unchanged. The reviewed private deepcopy/class substitutions do not patch process-global model functions or reference weights.
- For all **36 unchanged-control context cases**, prefill and one-decode retained-state counts agree exactly with the historical COG-EFFICIENCY-001 memory records.
- Independent recomputation matches every published cell median, empirical p95, minimum, maximum, per-seed decode median, all **84 paired ratios**, and their fixed-seed bootstrap bounds. No discrepancy was found.

## Continuation and state parity

- Maximum optimized-versus-original error across the 32-token teacher-forced continuation checks: **9.53674316406e-06**, below the unchanged **2e-4 absolute tolerance**. No tolerance was widened.
- Compaction-only output/state equality is exact in all 12 seed/context cases. All **48 candidate seed/context cases** produce exactly the same 32 greedy tokens as their unchanged COG counterpart.
- All 84 context cases pass caller-state nonmutation, prefill persistence, and exact post-continuation serialized/restored one-token continuation checks. Candidate checks also cover chunk/full consistency, chunk continuation, state structure/value comparison, and cross-runtime state continuation.
- All candidate state records at prefill, after one decode, and after 32 decode steps have retained storage equal to logical tensor bytes. Per-layer totals independently sum to every recorded total.

## Independently recomputed 1,024-token results

Pooled medians from 30 repetitions per entry (three seeds); decode pools 960 measured token calls per entry. All times are milliseconds.

| Entry | Full prefill | Chunk-256 prefill | Decode per token | Prefill backing KiB | One-decode backing KiB |
|---|---:|---:|---:|---:|---:|
| liquid-original | 78.738021 | 108.183635 | 4.5812525 | 2726.625 | 306.750 |
| liquid-compact | 70.226513 | 95.606046 | 4.6729535 | 304.500 | 304.500 |
| liquid-recurrence | 69.114283 | 100.682888 | 4.5096555 | 304.500 | 304.500 |
| liquid-conv | 69.508396 | 92.748094 | 3.9392655 | 304.500 | 304.500 |
| liquid-combined | 73.061941 | 102.585643 | 3.4609175 | 304.500 | 304.500 |
| gru-original | 169.817467 | 179.629506 | 1.6615455 | 4.500 | 4.500 |
| gqa-original | 75.865204 | 102.713611 | 4.8364205 | 4608.000 | 4612.500 |

## Decode interpretation

| Context | Original / combined | Descriptive 95% interval | Original / GRU | Combined / GRU | Combined / GQA |
|---:|---:|---:|---:|---:|---:|
| 128 | 1.302298 | 1.247116–1.350522 | 2.727244 | 2.104818 | 0.958213 |
| 256 | 1.321858 | 1.296562–1.346796 | 2.909113 | 2.184497 | 0.955823 |
| 1024 | 1.342948 | 1.271256–1.366472 | 2.827185 | 2.095264 | 0.738467 |
| 4096 | 1.282337 | 1.188612–1.432468 | 2.725979 | 2.220540 | 0.473332 |

At 1,024 tokens, the combined variant has **1.3429x** original/optimized paired decode speedup, equivalent to **25.54% lower latency** using that paired-ratio summary. It still takes about **2.095x GRU decode time**. The optimization reduces the disadvantage; it does not eliminate it.

The convolution ablation gives a consistent paired decode improvement in all four contexts. Recurrence specialization alone is inconclusive in three contexts at these descriptive intervals. Compaction alone does not improve decode latency; its benefit is retained storage. Combined improvements are measured outcomes and should not be inferred by adding isolated ablation percentages.

These ratios pair the median of each 32-token decode trajectory within identical seed/context/repetition blocks. They differ from ratios of pooled medians and from the original study's summed-trajectory paired endpoint. Numerator/denominator orientation matters: original/optimized greater than one is faster optimized inference; optimized/GRU greater than one still favors GRU.

## Independently recomputed storage reductions

| Prompt tokens | Original prefill KiB | Combined prefill KiB | Reduction | Original / compact |
|---:|---:|---:|---:|---:|
| 128 | 567.750 | 161.625 | 71.532365% | 3.512761x |
| 256 | 998.625 | 304.500 | 69.508074% | 3.279557x |
| 1024 | 2726.625 | 304.500 | 88.832348% | 8.954433x |
| 4096 | 9638.625 | 304.500 | 96.840836% | 31.653941x |

At 1,024 tokens, the unchanged COG prefill allocation decomposes into **2,317.5 KiB convolution caches**, **122.25 KiB COG memory**, and **286.875 KiB sliding-attention KV**. After compaction these are **13.5**, **4.125**, and **286.875 KiB**. The source defect is unnecessary backing storage retained by small convolution/scan views. Most of this over-retention already disappears after one unmodified decode call; it cannot by itself explain sustained decode slowness.

The optimized 304.5 KiB state remains **67.6667x** the 4.5 KiB GRU state at contexts 256 and above. Sliding-attention KV accounts for **94.2118%** of this compact COG state. The requested optimization preserves this model's existing semantics; it does not change its architectural state requirement.

## Uncertainty and limits

- The primary model is Liquid-style COG, with six convolution, three COG memory, and three sliding-attention layers. These findings are not a benchmark of all Native/Unified COG architectures.
- Prefill measurements are noisy. The full-prompt arithmetic is unchanged except state compaction, and pooled medians alone do not establish a causal prefill speedup. Use the paired results and intervals; do not advertise the lower pooled prefill medians as a general prefill optimization.
- The bootstrap resamples paired repetition blocks separately within each fixed training seed. Its bounds describe within-run variability on one host; they are not population, cross-host, energy, GPU, or independent training-seed confidence intervals. Repeated timings can share host conditions and temporal correlation.
- Runtime claims are CPU FP32, batch one, two intra-op threads, one inter-op thread, PyTorch 2.10.0+cpu on the recorded AMD EPYC host. Preparation/copy cost is separate; all per-call compaction is included. Full vocabulary projection is preserved.
- Retained tensor backing storage is not whole-process RSS, allocator reservation, peak working memory, or joules. No new process-memory, GPU, energy, training-speed, or quality benefit was measured. Original A1 whole-process observations remain separate.
- Continuation tests establish behavior on the tested checkpoint/input cases. Contexts above the 256-token training window are systems extrapolation, not evidence of long-context task understanding. Persistence is a same-process filesystem round trip, not power-loss or device-reboot qualification.

## Audited evidence pins

Parent evidence archive SHA-256: `2265837442e61d10d6d29d46d396b95f872a92a96761c88c8f8b85fcc2bf9798`.

Parent enclosed timing SHA-256: `c7d805c61d793d37a0a20eb8265f27bbc4eaaa1f6d02c99c0fa5035f31c6d623`.

Paths below are relative to `research/cog-efficiency-002/` unless explicitly marked as repository paths.

| Audited file | SHA-256 |
|---|---|
| `results/primary/timings.jsonl` | `05b97272bec3546d270f7c212f3baa6061768bdcb33cc5c5f22cf8e32ab4442e` |
| `results/primary/completion.json` | `ac19ad4a49f792120cca221f3a39fb3a8219a9d4ae97ce64fcfd41793458b0cb` |
| `results/primary/checkpoint_checks.json` | `059a81c3e18456d6661036c3cd063b91ba30e056613839a12134f843f43022a9` |
| `results/primary/provenance.json` | `3a077d06080447d6c78e931ac66599199b7318591d4356a96d16863570bfd4fd` |
| `results/primary/summary.json` | `0b0dafae6de3b579c8850ca24342495664129224ffcf05bfced2da85cf851278` |
| `results/primary/RESULTS.md` | `f10a383ab42a998ae65cc88b955af275efe862b0df6d020b7a71c456949dd9bc` |
| `results/primary/code_hashes.json` | `90f0319b183369e809438ee71f0750783c4b313206bfb7bb42fdf8bc59318919` |
| `results/primary/protocol.json` | `75e42d533fc49602266e8a92cfff88ed94af80e3c6d41e6c00a0fc7942043bd5` |
| `aggregate.py` | `ef02622600e9371bead2df09daf02dd74bede6a194348a79ca1f69d28940d524` |
| `results/artifact_verification.json` | `44a7713e363540266680bf82e10adde2e87c7c78bc9bfbfe41af6598e600598a` |
| `results/artifact_metadata.json` | `9d92105281cae308500c1fa9ea0e36f2811d8c88cf5b9fac37ae300c02a754f0` |
| `results/primary/context_checks/17-1024.json` | `31d77235e5291d502136d1cd8dbd4a9f30e1a06572e128735096510353e7b838` |
| `results/primary/context_checks/17-128.json` | `215ce88bb0d45b35d09e73e3da481f95bf88bf83be0587e519d086c5975a0d93` |
| `results/primary/context_checks/17-256.json` | `a66b40a31de7dc4a013b1b00ae1d909b1696668d6c583338c1807e7f75437085` |
| `results/primary/context_checks/17-4096.json` | `7a08c3e9a246d7b6b310ad4fee40ef7590937cef3af811db18ba7d0087e0261c` |
| `results/primary/context_checks/29-1024.json` | `49230ac883f81f6190ae57d2f6b411f3aa26f83fd50582d451834330355a6d2b` |
| `results/primary/context_checks/29-128.json` | `3b57ec02926a2c3a6bc9870777d39e71dfbf25bc1bfb57f2b8673dffdc3e52f2` |
| `results/primary/context_checks/29-256.json` | `b92ffdbd788bb542ab583bdbae788162353f2187be3e94904c18beb99c0497d4` |
| `results/primary/context_checks/29-4096.json` | `e2b210bcb703364873f7d0ab82803e6f7f6115dc68c951293c3fae417c73273e` |
| `results/primary/context_checks/43-1024.json` | `64f8c44e8c47c5f72c560cdfe7a04653e6c10cae5e69c99458d4aef432507010` |
| `results/primary/context_checks/43-128.json` | `5298f152b1e50b89b3f9ce5a9a0fe2985779e5ed2831f6269041c87c60b62d80` |
| `results/primary/context_checks/43-256.json` | `e2da3cb1ffc22bdb94390d23cbab1666ac4b4d83c327d160368cf7bc6eb05ae5` |
| `results/primary/context_checks/43-4096.json` | `8b5a5d149b7c6f400548d768cd198a10bb6e7660c832d4afd690b5af40b060a8` |

### Execution source pins

Each repository path below also has an identical copy under `results/primary/source/`.

| Repository path | SHA-256 |
|---|---|
| `research/cog-efficiency-002/run_study.py` | `97c96bfb97159f0564f5331110c6eca02c3410d6738d8c893675a1a7e6f70b13` |
| `research/cog-efficiency-002/protocol.json` | `71553836021959533365bd991f2158e83bbaa058351446ba05208b5e7bd5ff62` |
| `research/cog-efficiency-002/optimized_runtime.py` | `33573d0c3dbf0ad8c6fda12d98106ece1263bf8873c09d3dacd3026ec815746d` |
| `research/cog-efficiency-002/preserved_parent_files.json` | `10952cc62fd69933056247250194f1bb666b3db9c7a56d90400232efaa1390a7` |
| `research/cog-efficiency-001/checks.py` | `f510b1cfaa5f05cbf089d0c235058456800f3bb788f5ee123ed75d71076e5d2c` |
| `research/cog-efficiency-001/benchmark.py` | `279c51f514b1f5fe50db318acd024a1dd616723f8100229ec4894567a500054f` |
| `research/cog-liquid-001/model.py` | `d71f1aaa6808de951d82aca1bfdf3ec7f39f2c08ce99b238a570de1afd319ae2` |

Audit performed independently from the raw primary evidence and local preserved source on December 6, 2026. The only file created or changed by this audit was `research/cog-efficiency-002/AUDIT.md`.
