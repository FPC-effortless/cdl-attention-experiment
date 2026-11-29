# Experiment 015 results

Development-selected family: cond. All primary rows have 960 episodes per column. Three seeds use 320 episodes each. A strict episode has four correct next-token answers.

| Family | Clean | Two other records | New names | New source words | All changes |
|---|---:|---:|---:|---:|---:|
| parent | 372 | 94 | 0 | 4 | 0 |
| basic | 301 | 92 | 3 | 0 | 3 |
| native | 256 | 154 | 8 | 4 | 4 |
| bank | 285 | 180 | 41 | 6 | 7 |
| content | 937 | 921 | 419 | 0 | 0 |
| boot | 960 | 960 | 334 | 0 | 0 |
| lag | 640 | 640 | 640 | 0 | 0 |
| cond | 960 | 960 | 934 | 0 | 0 |
| lex | 937 | 938 | 943 | 0 | 0 |
| shape | 819 | 811 | 816 | 0 | 0 |
| lex_permuted | 947 | 946 | 928 | 0 | 2 |
| shape_permuted | 960 | 960 | 960 | 0 | 0 |
| GQA_parent | 81 | 6 | 1 | 8 | 0 |
| GQA_adapted | 134 | 55 | 58 | 12 | 9 |
| GRU_parent | 0 | 0 | 0 | 0 | 0 |
| GRU_adapted | 0 | 0 | 0 | 0 | 0 |
| optional_gate_operating_point | 960 | 960 | 934 | 0 | 0 |
| balanced_initials_0 | 955 | 957 | 957 | 0 | 0 |
| balanced_initials_1 | 953 | 928 | 853 | 62 | 55 |

## Additional vocabulary challenge

Each roster or source pair is tested on 192 episode evaluations pooled over three seeds; the same facts are reused across lexical variants.

| Change | Parent | Selected |
|---|---:|---:|
| clean | 70 | 192 |
| load2 | 16 | 192 |
| spaces | 64 | 189 |
| names0 | 0 | 188 |
| names1 | 0 | 192 |
| names2 | 3 | 191 |
| names3 | 0 | 183 |
| source0 | 2 | 178 |
| source1 | 1 | 188 |
| source2 | 3 | 25 |
| source3 | 8 | 0 |
| source4 | 0 | 0 |
| source5 | 72 | 0 |
| combined0 | 0 | 176 |
| combined1 | 1 | 175 |
| combined2 | 0 | 24 |
| combined3 | 0 | 0 |
| combined4 | 0 | 0 |
| combined5 | 1 | 0 |

Controlled branch initialization replicates and per-seed scores are in summary.json. Corresponding numeric labels for name rosters and source families are defined in confirm.py.

## Later source repair on six reserved pairs

Each pair has 192 strict episode evaluations per column. The follow-up was selected on development. These six pairs were reserved before its audit was examined.

| New pair | Parent | Main finalist | Source follow-up | Source follow-up with two distractors and new names | Completed-word run |
|---|---:|---:|---:|---:|---:|
| Sworn/Shaky | 70 | 53 | 19 | 14 | 21 |
| Cited/Dodgy | 65 | 192 | 0 | 0 | 30 |
| Legit/Phony | 72 | 85 | 3 | 7 | 16 |
| Verity/Canard | 0 | 0 | 0 | 0 | 18 |
| Solid/Fishy | 71 | 180 | 36 | 15 | 49 |
| Credible/Doctored | 0 | 2 | 0 | 0 | 31 |

## Spelling diversity at fixed initialization

All continuations have 384 additional updates. Baseline and random-name runs share the fact and source sequence.

| Native seed | Branch initialization | Original roster, new-name successes /320 | Generated identifiers, new-name successes /320 | Additional four rosters, original /256 | Additional four rosters, generated /256 |
|---|---|---:|---:|---:|---:|
| 9731 | 9731 | 320 | 320 | 256 | 256 |
| 9731 | 13115 | 80 | 247 | 123 | 227 |
| 9731 | 34115 | 314 | 320 | 250 | 254 |
| 9743 | 9743 | 320 | 320 | 256 | 256 |
| 9769 | 9769 | 320 | 320 | 256 | 256 |
