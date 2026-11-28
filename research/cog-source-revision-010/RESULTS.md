# Official revisions and matched rumors

All counts from the blank-correct column through strict success condition on answering both original facts correctly with a neutral suffix. Strict success requires all four official/rumor answers to be correct. The votes in one row combine three seeds. They are repeated configurations, not independent samples.

| Arm | Prior training | Write scale | Episodes | Blank correct | Updated target | Retained other on update | Rejected rumor, both correct | Strict on blank-correct | Strict, unconditional | Output differs by source, unconditional |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C | delay | 1.0 | 1536 | 644 | 502 | 552 | 95 | 0 | 0 | 14 |
| C | delay | 0.5 | 1536 | 644 | 135 | 601 | 456 | 1 | 1 | 22 |
| C | delay | 0.0 | 1536 | 644 | 24 | 610 | 584 | 1 | 1 | 17 |
| C | record | 1.0 | 1536 | 336 | 124 | 257 | 139 | 4 | 6 | 184 |
| C | record | 0.5 | 1536 | 336 | 82 | 276 | 196 | 8 | 9 | 201 |
| C | record | 0.0 | 1536 | 336 | 33 | 290 | 250 | 3 | 5 | 204 |
| C | rumor | 1.0 | 1536 | 412 | 174 | 300 | 135 | 1 | 4 | 171 |
| C | rumor | 0.5 | 1536 | 412 | 103 | 324 | 205 | 6 | 10 | 213 |
| C | rumor | 0.0 | 1536 | 412 | 26 | 345 | 262 | 1 | 3 | 231 |
| GQA | delay | 1.0 | 1536 | 612 | 111 | 582 | 459 | 0 | 0 | 6 |
| GQA | record | 1.0 | 1536 | 464 | 41 | 423 | 354 | 1 | 1 | 64 |
| GQA | rumor | 1.0 | 1536 | 612 | 78 | 551 | 465 | 2 | 5 | 162 |
| GRU | delay | 1.0 | 1536 | 100 | 27 | 49 | 25 | 0 | 0 | 0 |
| GRU | record | 1.0 | 1536 | 176 | 41 | 129 | 100 | 0 | 0 | 28 |
| GRU | rumor | 1.0 | 1536 | 128 | 13 | 93 | 78 | 0 | 1 | 54 |
