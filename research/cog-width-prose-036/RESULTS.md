# COG-036 matched width and prose results

24 trained continuations across two families, four configurations per family and three seeds. The primary comparison below widens the recurrent backbone. The separate terminal feed-forward controls and all per-marker, per-seed and paired results are in summary.json. All trained variants within a seed saw the same 64 worlds and eight full prompts per world.

## Independent 48-world confirmation

Each cell shows acquisition / reversals / strict worlds. The five-marker aggregate denominators are 5,760 / 1,440 / 720. Per-marker denominators are 1,152 / 288 / 144. Conditions are paired within worlds and seeds.

| Recurrent width / address dimensions | Parameters | All markers | Log | Desk | Local file | Daily memo | Weather report |
|---|---:|---|---|---|---|---|---|
| Frozen COG-033 | 1089150 | 3687 / 235 / 29 | 896 / 170 / 29 | 333 / 44 / 0 | 766 / 20 / 0 | 950 / 0 / 0 | 742 / 1 / 0 |
| 128/24 | 1089150 | 3617 / 229 / 30 | 897 / 157 / 30 | 362 / 57 / 0 | 728 / 14 / 0 | 922 / 0 / 0 | 708 / 1 / 0 |
| 128/96 | 1107726 | 3619 / 227 / 30 | 888 / 155 / 30 | 359 / 56 / 0 | 729 / 15 / 0 | 924 / 0 / 0 | 719 / 1 / 0 |
| 384/24 | 8799438 | 3614 / 233 / 33 | 896 / 159 / 33 | 365 / 58 / 0 | 724 / 16 / 0 | 920 / 0 / 0 | 709 / 0 / 0 |
| 384/96 | 8799510 | 3617 / 233 / 33 | 884 / 157 / 33 | 357 / 57 / 0 | 724 / 17 / 0 | 932 / 1 / 0 | 720 / 1 / 0 |

The combined expansion changed immediate acquisition by 0, target reversals by +4, and strict worlds by +3. The respective paired 95% intervals were [−26, +26], [−2, +12], and [−1, +7]. All three extra strict successes occurred on Log. The intervals resample worlds with the three seeds held fixed. This experiment used a warm-started continuation with frozen endpoint components and a short token budget.

| Width / addresses | Effective rank of four owner write keys | Smallest measured Gram eigenvalue | Mean fraction of key energy in added coordinates |
|---|---:|---:|---:|
| 128/24 | 3.034 | 0.0085 | 0.000 |
| 128/96 | 3.028 | 0.0086 | 0.018 |
| 384/24 | 3.033 | 0.0085 | 0.000 |
| 384/96 | 3.026 | 0.0086 | 0.020 |

## Causal replay

Each cell shows target reversals / strict worlds. Clean writes are taken from the matched Log passage. The remainder of the state for the question comes from the marked passage.

| Marker | Native | Header only | Five digits only | Header and digits | All other bytes only | All non-digits | Digits and other bytes | Entire matrix history |
|---|---|---|---|---|---|---|---|---|
| Desk | 44 / 0 | 44 / 0 | 170 / 25 | 171 / 25 | 44 / 0 | 43 / 0 | 169 / 25 | 171 / 25 |
| Local file | 12 / 0 | 10 / 0 | 164 / 24 | 165 / 24 | 13 / 0 | 13 / 0 | 167 / 25 | 170 / 25 |
| Daily memo | 0 / 0 | 0 / 0 | 144 / 18 | 165 / 24 | 0 / 0 | 0 / 0 | 151 / 20 | 170 / 25 |

## Prose QA

The SQuAD v1.1 dev panel includes 96 questions from 48 articles, repeated on three seeds. Greedy generation uses the full vocabulary. The count intervention uses 36 questions from 15 articles with an original and edited answer of two or three. A paired success requires answering correctly under both texts.

| Model / evidence | Exact out of 288 | Mean token F1 | Gold nats/byte |
|---|---:|---:|---:|
| 033 evidence | 0 | 0.0000 | 12.986 |
| 033 swapped | 0 | 0.0000 | 12.9827 |
| 035 evidence | 0 | 0.0000 | 12.9715 |
| 035 swapped | 0 | 0.0000 | 12.9459 |
| 128/24 evidence | 0 | 0.0000 | — |
| 384/96 evidence | 0 | 0.0000 | — |

Neither sized continuation solved any of 108 two-versus-three count pairs, even with output restricted to four digits. The sentence-overlap reference solved all 36 distinct pairs on this deliberately easy subset. On the two-source probes, both COG-033 and COG-035 scored 0/108 on the strict test for each directive treatment. This test crosses presentation order, the trusted source and source-to-value assignment. A prose directive yielded some correct reversals in isolation (22/432 for COG-033 and 19/432 for COG-035), but these did not survive all eight conditions. The masked rule serves as an ambiguity control.

## Reproduction

Read METHODS.md and run datasets036.py to restore the public text. Checkpoint archives contain exact PyTorch state dictionaries and a SHA-256 manifest.
