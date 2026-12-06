# COG-LM-CURVE-003: paired continuation results

Both approximately 17M models reached the scheduled final milestone: 8,192 updates and 50,331,648 new WikiText byte targets each, with the same locked draw. All eight per-arm milestone receipts survived MoLab sandbox reclamation. The terminal exit file did not. The final receipts establish completed training exposure, not successful export of every checkpoint.

## Matched exposure

Development bits per byte (BPB); lower is better. Training times are cumulative timed update seconds, excluding evaluation and checkpoint I/O, not end-to-end job time or equal FLOPs.

| New byte targets | COG BPB | Attention BPB | COG seconds | Attention seconds |
|---:|---:|---:|---:|---:|
| 0 | 1.695641 | 1.710956 | 0 | 0 |
| 786432 | 1.682660 | 1.700553 | 16.408 | 3.072 |
| 4718592 | 1.664799 | 1.673710 | 95.316 | 18.199 |
| 18874368 | 1.634521 | 1.594387 | 380.582 | 72.066 |
| 50331648 | 1.591661 | 1.438975 | 1019.320 | 191.271 |

COG had the lower starting loss and retained a small lead at 4.72M new targets. Attention led at the next recorded matched milestone (18.87M). By 50.33M attention reached 1.438975 BPB to COG's 1.591661, about 9.59% lower relative to COG. The final paired timing ratio was 5.33× in favor of attention. Neither curve was flat between the last two paired checkpoints; this work does not establish a sufficient pretraining budget or an architecture-level ceiling.

## Matched timed-update budget

| Nominal seconds | COG updates | Attention updates | COG dev BPB | Attention dev BPB |
|---:|---:|---:|---:|---:|
| 30 | 238 | 1268 | 1.677357 | 1.656825 |
| 60 | 483 | 2554 | 1.670036 | 1.606448 |
| 120 | 968 | 5124 | 1.660149 | 1.525762 |

Attention led at all shared time thresholds. Its run ended at 191.27 timed seconds; no matched 240/480/900-second attention measurements were made. These are checks on a single continuation pair, not a multi-seed final benchmark. The models resumed different historical checkpoints with separate tuned learning rates. The dev panel is reused; neither official TEST nor the independent generation evaluation was opened or scored.

## Custody and next decision

Four attention checkpoint payloads were found and SHA-256 verified inside the reopened notebook cache. All four COG checkpoint hashes appear in the saved receipts, but no corresponding COG checkpoint payloads were found in the recovered run files or run cache after reclaim. An archived receipt is not a usable checkpoint. No exact new checkpoint bytes were confirmed outside MoLab.

Do not replace the native architecture or infer a memory/binding failure from next-byte loss. For generation, first recover or reproduce the exact checkpoint pair with off-notebook checkpoint custody verified before spending another full training budget. Use authentic held-out passages and compare the same continuation with its original earlier context, an unrelated prefix and local-only context. Keep TEST sealed until the protocol and checkpoint hashes are locked.

- [Pinned protocol](https://github.com/FPC-effortless/cdl-attention-experiment/blob/dc5116abfb2f70e07affb8ab95f98c0016069739/research/cog-lm-slot-read-001/grounded/curve003/PROTOCOL.md)
- [Pinned executed runner](https://github.com/FPC-effortless/cdl-attention-experiment/blob/cdaf5f887e6b1c56a2250e6efefcff0b8936bdb6/research/cog-lm-slot-read-001/grounded/curve003/train_curve003.py) (SHA-256 `7350c80910b26e32f6c145884cd2083e2ccbd1f142de2b68db350246a81300c5`)
- `RECOVERED-AGGREGATES.json`: full precision aggregates and receipt/payload digests. Per-article values remain in the MoLab receipts; these aggregates do not include any corpus text or weights.
