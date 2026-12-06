# COG-LM-CHUNK-DRIFT-001

Ran the original 17M native COG, grouped scan alone, and grouped scan plus affine delta from the same exact trained model/AdamW parent at optimizer step 4,200. PyTorch 2.11.0+cu130 on MoLab's RTX PRO 6000. All arms used the earlier Foundation experiments' CUDA matmul mode `high` with FP32 tensors. Both sequence lengths used 16 matched optimizer updates, batch size eight, with a fixed seeded draw from a uniform reservoir of the full pinned WikiText training partition. The 512-byte and 768-byte draws used different articles. Order rotated across the three implementations within each update. No synthetic or protected TEST examples and no persistent candidate weights.

| Context | Reference median | Scan only | Scan and affine delta | Paired median speedup |
|---|---:|---:|---:|---:|
| 512 bytes | 408.21 ms | 194.98 ms | **105.59 ms** | **3.91×** |
| 768 bytes | 628.21 ms | 258.00 ms | **121.03 ms** | **5.14×** |

Medians use the last 12 synchronized steps per condition, excluding the first four as warmups. Speedup is the median of per-update paired ratios, not the ratio of the medians. These measure full training steps with data already on the GPU, not cached decoding or a fresh COG versus Transformer benchmark.

All four candidate/context combinations passed the preregistered numerical gate. For the combined version, the worst development loss difference across four snapshots was **0.0001554 bits/byte** and the lowest agreement on the top next-byte prediction was **99.951%**. The largest training loss difference was below **0.000030 nats/byte**. The probe used eight fixed development passages with chunked processing from saved prefix state at steps 0, 4, 8 and 16. This is preservation of the baseline's behavior, not improved language quality or proof of stability over a full run.

The combined implementation is now eligible as the COG training candidate for matched recipe calibration. Retain the native reference as a rollback and verify longer-window behavior and multi-seed stability before promoting. At the measured 768-byte step rate, the combined path processed approximately 50.8K training targets/sec; 100M targets would be about 33 minutes of GPU step time if that pace holds, before validation, checkpointing and staging. This is a budget projection, not a proposed sufficient budget. No long training or inference qualification was started.

[Preregistered code and numerical gates](https://github.com/FPC-effortless/cdl-attention-experiment/blob/226380a4b988b736b760940b48cf79c0a9abb251/research/cog-lm-slot-read-001/grounded/kernels001/chunk_drift.py) · [The two implementation changes and parity evidence](https://github.com/FPC-effortless/cdl-attention-experiment/blob/cd8224bc099534b60bbaeddb7c1078bf143e6b30/research/cog-lm-slot-read-001/grounded/kernels001/REPORT.md).

The compact receipt preserves all 96 step timings, the two draw digests, the maxima for the numerical gate, and final development losses directly from visible MoLab outputs. The complete per-step and per-probe JSON remains in the notebook.
