# Independent review

An independent reviewer inspected the unchanged model source, correctness utilities, benchmark design and complete raw results. The model and training source were not modified.

Four meaningful utility tests passed, including rejection of a deliberately broken carried-state implementation and detection of retained backing storage and aliased allocations. The trained campaign passed all 21 checkpoint gates and all 84 context gates. All 84 original session-state persistence cases reproduced continuation logits exactly.

The raw audit found 840 unique timing rows, exactly matching the planned combinations, and 26,880 measured decode calls. Input hashes match across all architectures within each seed/context. Each measured block contains all seven architecture-order positions exactly once. The reviewer independently recomputed medians, empirical p95 values, throughput, 840 paired ratios, training quality means and retained-state summaries with zero discrepancies.

Frozen timing evidence SHA256: `c7d805c61d793d37a0a20eb8265f27bbc4eaaa1f6d02c99c0fa5035f31c6d623`.

The process-RSS audit rejected the original inherited `ru_maxrss` counter for architecture comparisons and independently reproduced the problem with a nonmodel allocation/exec probe. See `AMENDMENT_A1.md` and the separate post-exec memory evidence. This defect does not invalidate elapsed-time or tensor-storage measurements.

Median paired Liquid-style COG/GRU time ratios, matched by seed/context/repetition:

| Prompt tokens | Full prefill ratio | 32-token decode trajectory ratio |
|---:|---:|---:|
|128|0.5753|2.7017|
|256|0.4801|2.7350|
|1024|0.4017|2.7624|
|4096|0.4170|2.7992|

Paired ratios and ratios of pooled medians are different summaries and must be labeled separately. These measurements favor COG for prompt processing and GRU for decoding in the tested eager CPU implementation. They do not establish a universal architecture winner, task competence, GPU behavior or energy use.

A1 review confirmed all 84 supplemental cases, exact tensor-storage agreement, exact continuation after restoration, and unchanged timing evidence. Because approximate Linux VmHWM readings decreased slightly across stages in 50 of 84 cases (maximum 776 KiB), the final aggregation reports the maximum observed VmHWM or VmRSS across all recorded post-exec stages. Raw A1 observations and the executed worker are unchanged. The aggregator enforces the timing-file SHA256 recorded by A1.
