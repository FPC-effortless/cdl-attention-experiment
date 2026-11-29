# COG-038 results

## Seed 9533 causal replay

Each column scores 1,536 queries. A target-isolated donor retains the queried pair in its original position.

| Intervention | Correct, original | Correct, repeat |
|---|---:|---:|
| native | 1407 | 1421 |
| omit | 1421 | 1431 |
| gain | 1435 | 1443 |
| align | 11 | 13 |
| norm_only | 1395 | 1394 |
| direction_only | 1490 | 1490 |
| banks | 1474 | 1480 |
| r1 | 1501 | 1495 |
| banks_r1 | 1536 | 1535 |

On the original panel, 82 original absent predictions became correct under omission and 84 new absent errors appeared. On the repeat these counts were 67 and 78. Combined donor matrix and layer-two recurrent replacement is an oracle result. It measures recoverability, and uses knowledge of the queried target.

## Retrieval after 18 passes

Paired families correct out of 3,000 per seed. Fresh uses 388181. Audit uses the original held-out families again. All six nine-pass checkpoint predictions matched the original audit files.

| Seed | Panel | COG, 9 | COG, 18 | GQA, 9 |
|---|---|---:|---:|---:|
| 9503 | fresh | 2649 | 2997 | 2685 |
| 9503 | audit | 2628 | 2994 | 2715 |
| 9517 | fresh | 2060 | 2711 | 2923 |
| 9517 | audit | 2085 | 2701 | 2915 |
| 9533 | fresh | 2197 | 2766 | 2907 |
| 9533 | audit | 2227 | 2798 | 2919 |

The extended COG configuration bundles additional training, lower learning rate and wider payload. Nine-pass GQA is a historical benchmark. The tenth-pass payload comparison holds rate, batch order and exposure fixed. It reuses the COG-037 narrow checkpoint for 9517 and trains two additional narrow references. Narrow runs used one CPU thread and wide runs used two.

## Paired comparisons

Intervals resample families together across all three fixed seeds. Differences count paired families out of 9,000. Direction supervision is evaluated on 388213.

| Comparison | Before | After | Change | 95% interval |
|---|---:|---:|---:|---|
| distill-weak | 7700 | 7704 | 4 | [-18.0, 26.0] |
| distill-strong | 7700 | 7595 | -105 | [-140.0, -68.375] |
| distill-shuffle | 7700 | 7715 | 15 | [-3.0, 34.0] |
| axis10 | 7983 | 8192 | 209 | [177.0, 243.625] |
| fresh-HH9-to-HH18 | 6906 | 8474 | 1568 | [1492.0, 1644.625] |
| fresh-GQA9-to-HH18 | 8515 | 8474 | -41 | [-98.0, 22.0] |
| audit-HH9-to-HH18 | 6940 | 8493 | 1553 | [1481.0, 1629.0] |
| audit-GQA9-to-HH18 | 8549 | 8493 | -56 | [-112.0, 2.625] |

## Byte-passage bridge

| COG-035 primary panel | Correct / 11,520 | Wrong other-current | Absent | Target reversals / 1,440 | Strict / 720 |
|---|---:|---:|---:|---:|---:|
| Frozen parent | 8560 | 2093 | 329 | 600 | 97 |
| Fitted payload 8 | 8564 | 2122 | 319 | 609 | 92 |
| Fitted payload 32 | 8578 | 2107 | 308 | 611 | 95 |

The paired 95% interval for wrong other-current errors at payload 32 minus payload 8 spans −38 to +7 on the primary panel, and −34 to +7 on the repeat. The 035 bridge provides no demonstrated reduction over the original frozen parent. See summary.json for all controllers, world clusters, added header checks, calibration and per-seed counts. METHODS.md defines all metrics and donor operations.
