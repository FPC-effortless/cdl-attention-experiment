# COG-032 results

Each 48-world panel uses three COG-031 interpolated checkpoints. Triples below are immediate correct / revised-person reversals / strict all-16 successes, with denominators 1,152 / 288 / 144. Tests use the same underlying worlds within each panel.

## Marker controls

| Assertion change | Immediate | Reversals | All 16 |
|---|---:|---:|---:|
| Log | 844 | 193 | 30 |
| Tag | 717 | 195 | 22 |
| Lag | 816 | 194 | 26 |
| Fog | 792 | 202 | 27 |
| Note | 906 | 1 | 0 |
| Log-pad | 884 | 182 | 29 |
| Note-aligned | 466 | 0 | 0 |
| earlyNote | 905 | 0 | 0 |
| lateNote | 657 | 185 | 7 |
| bare | 853 | 184 | 26 |
| Entry | 810 | 184 | 17 |
| Memo | 900 | 0 | 0 |
| Cue | 933 | 145 | 26 |

The first two Note markers are sufficient for collapse. Shifting the following bytes one place with a space after Log preserves most reversals; deleting one space after Note to restore the offsets does not rescue them. The experiment establishes sensitivity to early marker processing. It does not establish a universal effect of a given word length.

## Causal and occupancy checks

After the two early Note assertions, grafting the matched Log fact matrix recovers 0/288 reversals, grafting the source register recovers 117, and grafting both layer states recovers 193. At the first two Note colons, blocking register loading recovers 37 correct reversals in total, blocking comparator sampling alone gives zero, and blocking both gives 188. Strict success is only 9/144 with both blocked. These interventions use known boundaries.

The median query-direction pre-write energies for Log are 1.028 at revision, 0.978 at the next new owner, and 1.022 at the last. Revision-versus-late-new AUROCs by seed are 0.473/0.475/0.560 for the byte-time query and 0.821/0.858/0.836 for the write key. Associative read energy depends on overlap with every stored trace. Positive energy cannot by itself establish that the owner is present.

## Independent 48-world confirmation

| Model | Log | Tag | Note | Memo | Bare | Historical Fresh C |
|---|---|---|---|---|---|---|
| parent | 872 / 158 / 18 | 748 / 165 / 14 | 912 / 1 / 0 | 900 / 0 / 0 | 877 / 154 / 17 | 882 / 181 / 24 |
| occupancy | 905 / 142 / 24 | 854 / 140 / 19 | 898 / 0 / 0 | 914 / 0 / 0 | 927 / 136 / 25 | — |
| trained | 919 / 152 / 20 | 774 / 156 / 15 | 940 / 0 / 0 | 926 / 0 / 0 | 917 / 153 / 21 | 929 / 174 / 29 |
| trained_occ | 958 / 138 / 25 | 879 / 142 / 24 | 921 / 3 / 0 | 916 / 1 / 0 | 954 / 139 / 24 | — |
| Retrained load decision | 866 / 158 / 19 | 748 / 165 / 14 | 315 / 37 / 0 | 461 / 43 / 0 | 873 / 156 / 17 | 885 / 184 / 24 |
| Dual endpoint veto | 993 / 137 / 25 | 973 / 130 / 25 | 886 / 112 / 18 | 965 / 125 / 17 | 995 / 134 / 23 | 1009 / 147 / 27 |

On the separate 36-world screen, randomized full-model final-answer training gave 1/216 Note reversals and 0/108 strict worlds; the original checkpoint gave 1/216 and 0/108. No independent test claim is made for the unselected consistency-loss arms. The marker-randomized endpoint fits use additional training labels. The dual veto uses two 129-coefficient linear scores with threshold 0.7. On Fresh C its improved immediate score came with fewer target reversals.

## Follow-up on another 48 untouched worlds

The selective variant only vetoes a hard register load and its accompanying sample at a delimiter when the incumbent model would load and the fitted load-endpoint score falls below the selected threshold. It adds 129 coefficients, shares the existing byte features and requires no marker identity or parser at inference. Development selection prioritized preservation of all three Log counts. The new confirmation panel was excluded from every enumerated training stream and prior evaluation panel.

| Condition | Parent | Selective | Paired difference |
|---|---|---|---|
| Log | 870 / 184 / 24 | 882 / 80 / 10 | 12 / -104 / -14 |
| Tag | 739 / 183 / 20 | 770 / 78 / 7 | 31 / -105 / -13 |
| Note | 884 / 0 / 0 | 958 / 68 / 8 | 74 / 68 / 8 |
| Memo | 866 / 0 / 0 | 907 / 67 / 8 | 41 / 67 / 8 |
| bare | 880 / 175 / 25 | 905 / 77 / 9 | 25 / -98 / -16 |
| New fact | 658 / 10 / 0 | 721 / 54 / 4 | 63 / 44 / 4 |
| freshC | 882 / 181 / 24 | 882 / 88 / 9 | 0 / -93 / -15 |
| Note4 | 896 / 0 / 0 | 946 / 88 / 5 | 50 / 88 / 5 |
| Note9 | 898 / 1 / 0 | 981 / 60 / 7 | 83 / 59 / 7 |

Note4 and Note9 change source-name length to four and nine letters, respectively; both retain first-letter minimal pairs. New fact is an unseen two-word assertion marker. Historical Fresh C uses its original Log grammar. summary.json reports world-paired bootstrap intervals with three fixed seeds, model-by-seed outcomes and diagnostics. These protocols test one family of controlled prose.

## Positive assertion-boundary detector

This follow-up fits a single 129-coefficient score for assertion marker ends using 128 training worlds with varied source lengths and marker spellings. Its development search compared masking both decisions at predicted assertion ends versus masking only if a register load would fire. The selector prioritized fixed-grammar preservation. Holdout comparisons use the same follow-up panel and parent observations as the selective variant.

| Condition | Parent | Assertion detector | Paired difference |
|---|---|---|---|
| Log | 870 / 184 / 24 | 870 / 184 / 24 | 0 / 0 / 0 |
| Note | 884 / 0 / 0 | 892 / 6 / 0 | 8 / 6 / 0 |
| Tag | 739 / 183 / 20 | 739 / 183 / 20 | 0 / 0 / 0 |
| Memo | 866 / 0 / 0 | 838 / 53 / 5 | -28 / 53 / 5 |
| bare | 880 / 175 / 25 | 880 / 174 / 25 | 0 / -1 / 0 |
| New fact | 658 / 10 / 0 | 731 / 11 / 0 | 73 / 1 / 0 |
| freshC | 882 / 181 / 24 | 882 / 181 / 24 | 0 / 0 / 0 |
| Note4 | 896 / 0 / 0 | 900 / 6 / 0 | 4 / 6 / 0 |
| Note9 | 898 / 1 / 0 | 871 / 6 / 0 | -27 / 5 / 0 |
