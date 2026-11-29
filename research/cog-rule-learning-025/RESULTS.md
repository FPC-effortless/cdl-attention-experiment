# COG 025 results

The 96 primary test worlds are scored at three starting seeds. The same-source reversal denominator is 576. The all-sixteen denominator is 288. All rosters use held-out spellings. See README.md for the protocol.

| Model | Near known reversals | Near novel reversals | Far novel reversals | Near known strict | Near novel strict |
|---|---:|---:|---:|---:|---:|
| parent | 65 | 16 | 1 | 2 | 0 |
| long-000-replay-640 | 260 | 30 | 1 | 21 | 1 |
| long-000-fresh-640 | 323 | 70 | 9 | 16 | 0 |
| long-110-fresh-640 | 126 | 57 | 7 | 9 | 1 |
| long-110-replay-640 | 118 | 52 | 7 | 8 | 1 |
| long-111-fresh-640 | 99 | 44 | 2 | 4 | 0 |

## Technical language and facts

160 further updates on identical factual examples. The two nonzero weights add next-byte prediction on separate technical training modules. The 24,576 evaluation targets come from held technical docstrings.

| Auxiliary weight | Bits per byte | Digit-group penalty (BPB) | Near known reversals | Near novel reversals | Near novel strict |
|---|---:|---:|---:|---:|---:|
| 0 | 19.577 | 9.401 | 347 | 34 | 0 |
| 0.05 | 5.615 | 0.494 | 313 | 53 | 0 |
| 0.25 | 4.947 | 0.156 | 291 | 45 | 3 |

## Reproduction

The first primary evaluation pool terminated after saving the training checkpoints. recover025.py replays missing panels directly from those files with smaller batches. All case counts come from completed evaluations. The reserved single-letter stress labels were changed before measurement after an overlap check rejected an initial choice.
