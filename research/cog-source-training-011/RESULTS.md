# Can direct supervision teach selective factual revision?

Strict success requires the new code for an official edit, the old code for a rumor, and the unchanged bystander code in both branches. Held columns each total 960 episode–seed evaluations. The same configurations are reused across panels. Practiced scores sum over 24 episodes for small-pool models and 768 for other rows.

| Architecture | Regime | Practiced | Baseline familiar | Familiar | New names | New wording | Longer gap | Source hidden | Familiar by seed |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| C | varied | 149 | 0 | 141 | 4 | 0 | 138 | 0 | [0, 124, 17] |
| C | small | 19 | 0 | 59 | 2 | 10 | 46 | 0 | [1, 31, 27] |
| C | masked | 0 | 0 | 0 | 0 | 0 | 0 | 0 | [0, 0, 0] |
| GQA | varied | 10 | 0 | 15 | 1 | 2 | 3 | 0 | [12, 3, 0] |
| GQA | small | 24 | 0 | 21 | 1 | 1 | 8 | 0 | [12, 7, 2] |
| GQA | masked | 1 | 0 | 1 | 0 | 4 | 1 | 0 | [1, 0, 0] |
| GRU | varied | 0 | 0 | 0 | 0 | 0 | 0 | 0 | [0, 0, 0] |
| GRU | small | 6 | 0 | 3 | 3 | 0 | 1 | 0 | [0, 1, 2] |
| GRU | masked | 0 | 0 | 0 | 0 | 0 | 0 | 0 | [0, 0, 0] |

## Interpretation

Varied-source COG training produced 141/960 strict successes on familiar held configurations; 124 came from seed 9743 and 17 from seed 9769. One seed scored zero. The same models yielded 4/960 on unseen names, zero on the new “Record”/“Gossip” labels and 138/960 with the longer familiar-label gap. Matched GQA and GRU scored 15 and zero on familiar held configurations. These architecture comparisons combine different previously trained parents and their responses to this budget. They are not general rankings.

Across all nine COG fits the first-layer write key, payload and effective gate at the revised digit were exactly equal in matched Log and Fib histories. Earlier background state can nevertheless change the delta-rule residual and what the question later retrieves. In all 141 strict varied-training successes, exchanging just the first-layer background matrices immediately before the digit transferred both source decisions while preserving the bystander. Before the marker, no transfer occurred. Immediately after the three marker letters it occurred on 139/141. End-of-history first-layer background swaps also transferred all 141; second-layer background or fast-state swaps alone transferred none on this selected set. These results establish a causal path on existing successes. They do not isolate individual rows, prove the static writer has learned source-aware parameters, or establish a transferable semantic rule. Synthetic state combinations and small seed count limit generalization.

## Equal-length supplementary controls

Each column totals 960 held episodes. Padding before the source has the same total length as the post-source gap. Doc/Lie have the same width as Log/Fib.

| Arm | Regime | Doc / Lie | Padding before source |
|---|---|---:|---:|
| C | varied | 0 | 142 |
| C | small | 41 | 51 |
| C | masked | 0 | 0 |
| GQA | varied | 3 | 6 |
| GQA | small | 16 | 14 |
| GQA | masked | 9 | 1 |
| GRU | varied | 0 | 0 |
| GRU | small | 4 | 3 |
| GRU | masked | 0 | 0 |
