# COG-TRANSFORMER-005 — same-host inference and full factorial extension

Evidence: https://github.com/FPC-effortless/cdl-attention-experiment/actions/runs/48912861107 ; one real 4096-byte update at seed 17; Intel Xeon Platinum 8370C, two threads; three timed repeats after warmup, randomized order, common validation text. These are reference implementations, not optimized production kernels or trained-quality measurements.

| Arm | 512 decode B/s | 4096 decode B/s | 8192 decode B/s | 8192 prefill B/s | 8192 persistent bytes |
|---|---:|---:|---:|---:|---:|
| GQA | 123.337 | 54.563 | 34.097 | 2113.045 | 100663296 |
| GQA+frontend | 120.306 | 53.191 | 33.875 | 2098.527 | 100663328 |
| Native | 84.510 | 84.508 | 83.609 | 4301.503 | 58400 |
| Hybrid local | 89.278 | 88.969 | 87.725 | 4252.742 | 1616672 |
| Hybrid fade-assisted | 86.718 | 68.990 | 67.993 | 2955.281 | 7939616 |
| Hybrid FIFO | 89.251 | 74.785 | 73.913 | 3062.497 | 7908128 |

At 8192 bytes local is 2.57x GQA decode and 2.01x prefill, fade-assisted 1.99x decode and 1.40x prefill. The reference GQA copies its growing cache; a production comparison needs a stronger baseline. At 512 bytes GQA decode is faster. Persistent storage excludes weights, temporary tensors and allocator overhead.

## Full eight-arm / three-seed matrix
The seven original architectures plus an explicit hard-router arm. Three independent seeds (17,29,43) at 245 updates / 2,007,040 target bytes. Prior runs:
- Seed 17 GQA/local/hard: completed (48833732447).
- Seed 29 GQA/local/fade, frontend/native/FIFO: previously submitted (48912780921); primary arms continue to 8M, compare only their 245-step validation row with the 2M panel.
- New 15 missing cells: seed 17 frontend/native/full/FIFO/fade; seed 29 full/hard; seed 43 all eight (48915756645).
- The new hard and fade variants have identical initial parameter budget and initialization by design, separately named. Engineering test verifies equality. Seed-specific real-document admission before training; no weakened tolerance. Failed arms remain recorded; they are not silently removed. Cross-branch comparison relies on unchanged common forward paths and matching corpus hashes. Held-out continuation is available only where checkpoint remains during the job, and seed 29 long-fit continuation is at 8M, not comparable to the 2M test panel.
- These are CPU research pilots. 24 cells at the matched checkpoint total 48,168,960 target bytes, not 2.1B; a full GPU campaign still required. Runner-dependent training timing cannot establish same-hardware training superiority.

## Decode candidates
Separate branch research/cog-transformer-005-decode: original full GQA vs single-owner preallocated KV control, original native/hybrid versus exact single-token delta algebra eliminating 1x1 triangular solve. Real inputs, same weights, paired numerical gate at original FP32 tolerance and zero next-byte mismatch, interleaved median timing, 512/8192/16384/32768 where eligible text exists. Capacity/setup reported separately; mutable preallocated cache is not a forkable state API. No production claim.
https://github.com/FPC-effortless/cdl-attention-experiment/actions/runs/48915907918

No GPU execution, merge, deployment or publication of checkpoint weights. The public workflow retains metrics and receipts only.
