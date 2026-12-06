# COG-LM-CURVE-003 launch and first checkpoint
Both models reached the first 128-update restart point from the pinned exact parents on MoLab CUDA. Each saw 786,432 byte targets from the verified paired draw. Held-out values are the existing 60-article WikiText development split, no final generation evaluation.

| Model | Prior BPB | Step 128 BPB | Synchronized training seconds | Saved checksum |
|---|---:|---:|---:|---|
| COG | 1.6956406744 | 1.6826604773 | 16.408279786 | `958a472bffac09da89fd543a163ca43c4a05a7799cc9d5f554243f292bbdd8d4` |
| Transformer | 1.7109562741 | 1.7005528443 | 3.072196974 | `5cffc47b78fd36b16585a88fa590e236db2856c2dbdbfab5d8b39879c16a2cce` |

The status cell displayed per-arm receipts and a corresponding checkpoint cache entry for each, with native COG already at update 256. These checkpoints are in MoLab persistence; no offsite weights from this curve have yet been verified. Bounded scheduled collector configured; final corpus test remains unopened.