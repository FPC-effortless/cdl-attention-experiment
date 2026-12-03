# COG-009 private GPU operator experiment

Status: prepared for review, not submitted. The candidate has CPU algebra, CPU kernel-interpreter and offline sm75 compilation evidence. Its CUDA execution and speed remain untested.

The destination is the private Kaggle script `eweewee2/cog-pair-free-009-fused-forward`. Submission transfers the frozen COG research source and measurement driver. No credentials, training data or model checkpoint are included. Internet is disabled. No fitting, optimizer update or CUDA backward experiment is performed.

| Item | Fixed plan |
|---|---|
| Allocation | Two Tesla T4s, computation on GPU0 |
| Provider hard cap | 900 seconds / 15 minutes |
| Internal execution budget | 750 seconds, including a30-second shutdown reserve; study soft budget at most690 seconds |
| Conservative allocation cost | At most 1,800 GPU-seconds / 0.5 GPU-hours |
| Paid scaling | Disabled |
| Runtime image | Same pinned image as completed006/007 |
| Methods | Original native chunk32; eager serial; fused serial |
| Fused configuration | Value tile16, four warps; fixed before results |
| Data | Identical generated FP32 dense inputs, key width24, value width32 |
| Prefill | Batch1/16, lengths128/512 |
| Carried decode | Batch1/16, 128 one-event calls, persistent state |
| Timed cells | 18 total; three warmups and five recorded repetitions each |
| Scheduling | Frozen seeded random method order within every warmup/recorded round |

All three operators compute the same post-write delta recurrence. No attention, new state dimension, sparse-route oracle or different model is substituted. The fused kernel moves the existing serial update into one GPU program per batch/value tile. It is an inference implementation candidate, not a trainable replacement or a claim of better agent memory.

The launcher uses a fresh job-specific Triton cache. Before warmed measurements, it records explicit compilation/cache-lookup time and first execution for the fused1/128/512-event specializations. These cold-start records are separate from steady-state comparison and include any compiler/cache or first-use work they encounter. Compilation success alone cannot pass the experiment.

The CUDA correctness gate first checks the actual fused source on18 shape/tile cases, including tails, empty input, zero/unit gates and streamed-prefix equivalence. A second gate compares every exact benchmark workload across all three methods, checking every decoded output, final state and unchanged inputs. Both gates must pass before any warmed timing. GPU validation failure, compiler failure, OOM or timeout leaves an incomplete study with the recorded failure.

For each workload, the same fixture is used across methods. The method order is shuffled in each round using a schedule frozen before execution; all raw orders and measurements are preserved. Prefill starts from the unchanged initial state. Decode resets a cloned initial state outside timing and uses identical contiguous one-event inputs prepared outside timing for every method. Only the latest decoded output/state is retained during timing. Python-loop and per-call allocation overhead remain included; projection, routing and input-layout preparation costs remain excluded and are disclosed.

Each trial records synchronized wall time, CUDA-event span, allocated-memory baseline, peak allocated memory, peak increment over that baseline, logical final-state bytes and actual retained backing storage. CUDA-event span includes stream gaps and is not labeled pure arithmetic time. The allocation increment excludes live fixture/prepared-input/reset-state storage; absolute baselines and preparation scope remain visible. This is isolated operator evidence, not full-controller serving performance.

Completed cells require all five recorded repetitions. Results preserve every raw trial, completed cell, source hash, compiler metadata, correctness outcome and driver status. Timeout/OOM/error panels remain incomplete, even if the provider process exits normally or returns partial files. Success requires correct CUDA outputs and a measured speed/memory benefit in the relevant workload; a prefill improvement cannot substitute for a decode result or establish learned long-task reliability.

Independent review found no blocking scientific or timing defect. Local engineering checks verify the frozen six-workload/144-trial schedule, contiguous decode fixture preparation, full versus streamed native/serial outputs, unchanged inputs and the exact source payload. They perform no CUDA execution, fitting or submission. The driver reserves30 seconds for termination/log cleanup before its750-second internal target; the900-second provider limit remains the hard total-wall safeguard.
