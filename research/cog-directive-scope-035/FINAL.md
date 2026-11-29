# COG-035 final comparison

A fresh panel of 32 worlds was generated separately for this comparison. The world configurations, owner names and source pairs are disjoint from the 12 development and 48 initial confirmation worlds in this cycle. All four candidates use the same three backbone seeds and question sets. The denominators are 768 immediate answers, 192 target reversals and 96 strict worlds.

| Condition | 033 | 032 | 034 | selective |
|---|---|---|---|---|
| Log | 543 / 111 / 12 | 645 / 89 / 16 | 555 / 88 / 12 | 552 / 94 / 11 |
| Desk | 221 / 28 / 0 | 682 / 76 / 16 | 493 / 75 / 6 | 608 / 76 / 7 |
| Local file | 465 / 6 / 0 | 520 / 46 / 9 | 590 / 73 / 10 | 462 / 71 / 7 |
| Daily memo | 614 / 1 / 0 | 628 / 70 / 12 | 580 / 80 / 8 | 652 / 62 / 7 |
| Note | 608 / 88 / 9 | 586 / 75 / 14 | 487 / 75 / 4 | 633 / 82 / 14 |
| Weather report | 470 / 0 / 0 | 693 / 69 / 12 | 595 / 78 / 8 | 684 / 81 / 14 |

The selective variant uses the same 7,266 learned coefficients as the soft byte controller. It permits a gain correction only when its ordinary-write probability reaches the selected threshold and the native gain falls below its cutoff. The two constants were selected on 12 development worlds. No test-time sentence labels, owner identities, or teacher gains are inputs. Historical Fresh C measures 1,152 immediate answers / 288 target reversals / 144 strict worlds.

| COG-033 Fresh C | Soft learned | Selective learned |
|---|---|---|
| 883 / 181 / 24 | 1020 / 133 / 27 | 923 / 142 / 19 |

The same-world donor control answers a different question. Of the 25 worlds solved completely by the matched Log run, the gain-only transplant recovered 24 with Desk, 24 with Local file and 14 with Daily memo. For Daily memo, transplanting all five gains, directions, and payloads recovered 16 of those 25. Replacing the first-layer matrix at question entry recovered 23. Residual marker effects remain outside the five digit gains. The comparisons do not assign those residuals to a single additional parameter or byte.

The split-stream checks reloaded each saved checkpoint for both controller variants and matched the full-passage evaluation within 0.002 logits. Per-world reference and trained-model results, confidence intervals conditional on the three seeds, choice records, verification errors and programs are in the archive.
