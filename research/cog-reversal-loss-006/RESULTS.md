# Reversal loss results

Counts sum over four fits. Each fit uses the same held panels. BPB and single-answer scores are four-seed means.

| Model | Loss | Seen symbol /1,024 | Seen English /1,024 | Held symbol /768 | Held English /768 | Held symbolic singles | Held English singles | BPB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| C | CE | 0 | 0 | 0 | 0 | 24.1% | 24.2% | 4.226 |
| C | CE + reversal | 0 | 0 | 0 | 0 | 25.9% | 25.4% | 4.253 |
| GQA | CE | 0 | 0 | 0 | 0 | 32.2% | 27.3% | 4.632 |
| GQA | CE + reversal | 0 | 0 | 0 | 0 | 32.3% | 25.7% | 4.605 |
| GRU | CE | 0 | 0 | 0 | 0 | 27.6% | 24.6% | 3.699 |
| GRU | CE + reversal | 0 | 0 | 0 | 0 | 25.0% | 25.0% | 3.721 |

## Transfer

Both answers correct out of 256 model–world evaluations.

| Model | Loss | Query swap | New names | New phrasing | Both new |
|---|---|---:|---:|---:|---:|
| C | CE | 2 | 1 | 0 | 0 |
| C | CE + reversal | 8 | 0 | 0 | 0 |
| GQA | CE | 1 | 3 | 2 | 0 |
| GQA | CE + reversal | 7 | 5 | 2 | 0 |
| GRU | CE | 8 | 0 | 0 | 0 |
| GRU | CE + reversal | 4 | 0 | 0 | 0 |

## Signed grid margins

Positive means the digit preference changes in the direction required by the facts and query.

| Model | Loss | Seen symbolic | Seen English | Held symbolic | Held English |
|---|---|---:|---:|---:|---:|
| C | CE | -0.00005 | -0.00001 | -0.00007 | -0.00002 |
| C | CE + reversal | 0.00001 | -0.00001 | 0.00001 | 0.00001 |
| GQA | CE | 0.00158 | 0.00042 | 0.00117 | 0.00032 |
| GQA | CE + reversal | -0.00022 | -0.00196 | -0.00010 | 0.00068 |
| GRU | CE | 0.00004 | 0.00000 | -0.00000 | 0.00000 |
| GRU | CE + reversal | 0.00000 | 0.00000 | -0.00002 | 0.00000 |

## Repeated-exposure calibration

Separate symbolic-only runs use one fixed eight-grid pool per seed, repeated for 256 updates without language replay. Both objectives have the same data and initialization within each seed. Values are counts of fully correct grids at the final update, ordered by seed.

| Loss | Seen /8 per fit | Held /192 per fit |
|---|---|---|
| CE | 8, 8, 8, 5 | 22, 24, 47, 5 |
| CE + reversal | 8, 8, 8, 8 | 25, 44, 52, 14 |
