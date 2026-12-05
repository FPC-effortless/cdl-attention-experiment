# COG-UNIT-001: independent peer communication

All nine matched fits completed on NVIDIA RTX PRO 6000 Blackwell Server Edition, PyTorch 2.11.0+cu130. molab notebook (hosted copy in the private archive). Original runtime JSON SHA-256: `28401885e2eaa70d76485a022b5d0afb2200c54cd2c5ea013c5500bfb1bf25da`; this report is a condensed transcription. GPU shutdown verified. No weights exported, no external datasets, no production COG changes.

15 independently parameterized units on a fixed tree, 960 bytes raw FP32 state, 12,418 allocated parameters, 480 updates × 32 training families (160 views per update); each of three seeds trained all three arms on identical inputs for that seed. The root receives an independent local bit and makes its answer from its own state after three relay rounds. Inputs are generated local instructions and data bits, not raw natural language, learned edges or an attention benchmark. The dense arm blends both local candidates, not global messages. The local-only control does not use its allocated routing/payload weights.

## Held-out results, 768 five-view families per fit

| Seed | Arm | Strict | Selected-leaf flip pair correct | Root instruction flip pair correct | Distractor invariance | Physical leaf route matches (3,840 views) |
|---|---|---:|---:|---:|---:|---:|
| 107 | Sparse one-sender | 288 | 294 | 652 | 738 | 1,009 |
| 113 | Sparse one-sender | 397 | 493 | 642 | 713 | 1,711 |
| 127 | Sparse one-sender | 391 | 391 | 768 | 737 | 1,941 |
| 107 | Dense two-neighbor | 768 | 768 | 768 | 768 | n/a |
| 113 | Dense two-neighbor | 768 | 768 | 768 | 768 | n/a |
| 127 | Dense two-neighbor | 768 | 768 | 768 | 768 | n/a |
| 107 | Local-only | 0 | 0 | 195 | 768 | n/a |
| 113 | Local-only | 0 | 0 | 396 | 768 | n/a |
| 127 | Local-only | 0 | 0 | 177 | 768 | n/a |

All nine fits scored zero strict after deleting messages or stopping at two rounds. Reversing selected senders in each sparse fit also yielded zero strict. The three-round inter-unit path causally carried task information, but that does not imply that the sparse model always followed the intended physical path. Sparse pooled strict outcomes 1,076/2,304 (46.7%); physical leaf route matches 4,661/11,520 (40.5%). The 90% per-seed strict and 95% route-match gates both failed for top-1. The three seeds used the same held-out families, so pooled counts are fit–family outcomes, not independent unique families.

## Eager GPU latency

Milliseconds per batched forward; seven synchronized timing groups, 20 forwards per group, median, data resident on GPU. No graph capture, training, checkpoint loading or transfer in this timing.

| Seed | Arm | Batch 1 | Batch 64 | Batch 256 | Training s |
|---|---|---:|---:|---:|---:|
| 107 | Sparse | 0.628895 | 0.705050 | 0.707860 | 3.518 |
| 113 | Sparse | 0.637206 | 0.711549 | 0.711132 | 2.789 |
| 127 | Sparse | 0.634923 | 0.713062 | 0.715941 | 2.750 |
| 107 | Dense | 0.697963 | 0.801249 | 0.800270 | 2.704 |
| 113 | Dense | 0.703151 | 0.806273 | 0.807529 | 2.685 |
| 127 | Dense | 0.670245 | 0.765946 | 0.766838 | 2.715 |
| 107 | Local-only | 0.327969 | 0.344224 | 0.362612 | 1.405 |
| 113 | Local-only | 0.327817 | 0.343498 | 0.344737 | 1.402 |
| 127 | Local-only | 0.326522 | 0.343343 | 0.344324 | 1.392 |

The sparse path saved roughly 9–11% latency comparing medians across seeds, while dropping more than half of strict correct outcomes versus dense. Not a quality-matched speedup. It used seven payload transformations versus fourteen; both paths scored fourteen candidates and updated all scheduled receivers.

**Decision:** Retain bounded two-neighbor communication as the reference for this separate research lane, not hard top-1. Next replace the supplied local direction bits with cues generated from observations, keep a dense control, and report independent route/answer correctness. Revisit sparse routing only if it preserves accuracy; do not extrapolate measured speed or infer energy/silicon benefit.
