# COG-033 endpoint distillation and source-register retention

Three inherited initialization seeds were evaluated separately. Results pool their counts. Each panel contains 48 world structures; each structure contributes two reversal pairs per seed. The same fitted weights and thresholds are used for all marker conditions within each arm. The two panels exclude enumerated training world identities and owner names. Fresh C is the historical fixed-template benchmark.

## Acceptance test

For each arm, require at least 181/288 Fresh C reversals and at least 115/288 for each of six held-out markers on each new panel. Note, Memo and New fact were known failure cases, while Item, Desk and Local file are additional transfer probes. Counts are point estimates. Each slash-separated result below is panel A / panel B, out of 288 on each panel.

| Arm | Fresh C immediate / reversals / strict | Note | Memo | New fact | Item | Desk | Local file | Pass |
|---|---|---|---|---|---|---|---|---|
| parent | 882 / 181 / 24 | 0 / 0 | 0 / 0 | 8 / 10 | 17 / 18 | 66 / 57 | 26 / 26 | False |
| broad | 1009 / 147 / 27 | 135 / 120 | 149 / 131 | 128 / 119 | 134 / 120 | 139 / 128 | 105 / 90 | False |
| 1-surgical-0 | 884 / 177 / 25 | 79 / 83 | 63 / 73 | 21 / 6 | 97 / 81 | 134 / 127 | 34 / 30 | False |
| 1-surgical-1 | 884 / 181 / 25 | 82 / 71 | 84 / 78 | 40 / 24 | 119 / 116 | 146 / 140 | 34 / 29 | False |
| 1-surgical-4 | 882 / 180 / 23 | 73 / 69 | 82 / 74 | 94 / 87 | 105 / 103 | 135 / 125 | 34 / 30 | False |
| bound_0_0_0.6 | 882 / 171 / 23 | 159 / 153 | 167 / 158 | 162 / 141 | 137 / 121 | 64 / 52 | 28 / 28 | False |
| bound_0_2_0.6 | 881 / 171 / 23 | 160 / 153 | 166 / 158 | 161 / 142 | 135 / 120 | 62 / 52 | 28 / 28 | False |
| guard:0.6 | 883 / 179 / 23 | 156 / 152 | 167 / 164 | 160 / 142 | 131 / 121 | 64 / 55 | 28 / 28 | False |

## Register and rollback checks

At the first Note or Memo marker colon the post-update register had cosine above 0.9999 with that exact word vector in all 576 traces for each marker and changed in all 576. At the corresponding Log and Tag boundaries it changed in zero. The incoming register matched the rule in 560/576. These are repeated traces across three seeds and correlated source/rule conditions. At the second Note colon it already held Note. The traces confirm the content overwritten in this grammar. They cannot identify which syntactic concept the model learned.

Fresh C rollback of the broad COG-032 repair (immediate / reversal / strict):

- Restore load 0, restore sample 0 → 1009 / 147 / 27.

- Restore load 0, restore sample 1 → 888 / 178 / 23.

- Restore load 1, restore sample 0 → 1010 / 149 / 28.

- Restore load 1, restore sample 1 → 882 / 181 / 24.

## Method and limitations

COG-031 and the broad COG-032 endpoint veto are frozen comparison models. The first search trained 12 configurations per seed: a 24-unit recurrent or local head, direct role labels or selective supervision at assertion boundaries, and original-Log endpoint BCE distillation weights 0, 1, or 4. Log passages and perturbed renderings use the same underlying examples. The word-boundary search fitted four models per seed and screened three thresholds per fit. Two heads use structural features only; two also see frozen first-layer context. Each learned veto receives byte-derived inputs, with explicit rule-load and revision-sample endpoints protected during training. Outputs act only when the incumbent register attempts a load. Stored replay targets are teacher probabilities. The marker labels and endpoint positions are supplied only at training time. The register-aware variant evaluates a cosine threshold at proposed loads; its development search tried five thresholds. Selection used 12 development worlds, first preserving development Log reversal and strict totals, then prioritizing the worst unseen-marker reversal count. All weight, architecture and threshold selections are listed in the choice files. Fixed grammar and held-out test inputs were not used for gradient updates. Featurization and loss families differ between searches; they do not isolate one causal factor across families.

The readout uses full-vocabulary argmax. Immediate acquisition is out of 1,152, target reversals out of 288 and strict all-16 worlds out of 144 per full panel. The 24-world stress tests halve those denominators. Stress conditions vary rule placement, introductory word, conflicting earlier rule, source length and marker variation. In the masked-rule test the two opposing rule inputs become identical. Perfect paired reversal is impossible. Paired bootstrap intervals in summary.json resample world structures and condition on the fitted seeds. There was no prose benchmark or speed measurement.

## Follow-up calibration and independent confirmation

The original, development-selected cosine cutoff was 0.6. A subsequent sweep used historical Fresh C explicitly for calibration. Of six cutoffs, 0.1 through 0.5 preserved all three historical benchmark counts or better; 0.5 was the largest qualifying cutoff. This makes Fresh C a calibration result for the follow-up model. The third panel of 48 worlds was excluded from all fitting and calibration and uses the same three seeds, fixed weights and cutoff for every marker. A separate counterfactual distillation arm fit the difference between an altered-marker training passage and aligned clean Log gate probabilities; it restored Fresh C but had weak Note transfer.

| Condition | Reference COG-031 | Broad COG-032 | Calibrated COG-033 | Paired distillation |
|---|---|---|---|---|
| freshC | 882 / 181 / 24 | 1009 / 147 / 27 | 883 / 181 / 24 | 882 / 181 / 24 |
| Log | 846 / 183 / 23 | 949 / 158 / 25 | 841 / 180 / 23 | 846 / 183 / 23 |
| Note | 850 / 0 / 0 | 868 / 134 / 19 | 926 / 151 / 19 | 932 / 22 / 1 |
| Memo | 857 / 1 / 0 | 941 / 151 / 19 | 865 / 161 / 18 | 881 / 77 / 8 |
| New fact | 636 / 12 / 0 | 975 / 131 / 18 | 683 / 143 / 22 | 897 / 180 / 23 |
| Item | 532 / 13 / 0 | 905 / 132 / 14 | 547 / 117 / 9 | 524 / 48 / 0 |
| Desk | 312 / 64 / 0 | 992 / 138 / 20 | 310 / 62 / 0 | 324 / 78 / 1 |
| Local file | 321 / 25 / 0 | 752 / 130 / 8 | 680 / 26 / 0 | 557 / 127 / 10 |

Triples are immediate acquisition / revised-person reversal / strict all-16. On panels A / B the calibrated checkpoint achieved the following reversal counts:

- Log: 186 / 176

- Note: 155 / 146

- Memo: 164 / 158

- New fact: 153 / 140

- Item: 128 / 120

- Desk: 65 / 57

- Local file: 28 / 28

## Reproduction and costs

The final model gates both endpoint decisions at a proposed register load using a learned word-boundary risk estimate and the cosine between the candidate key and the pre-update register. Inputs to the selected risk head encode the incoming delimiter, the significant byte before the word, and word length, derived causally from a 32-byte lookback. It uses the COG-031 comparator and native weights. Supervision identifies role and assertion boundaries during training; no literal marker-name check is applied during inference. The selected structural risk fit had no Log distillation term. The comparison with its otherwise matched distilled fit is reported above. The cutoff check uses the existing register state, and the implementation adds 9,314 neural weights and a buffer of 32 byte IDs. It also scans candidate load positions; its serving latency remains unmeasured. The 129 frozen scope coefficients inherited from COG-031 are also included in each checkpoint.

Each COG033-<seed>.pt contains full weights, scope coefficients and operating thresholds. Within the research source tree use checkpoint033.load_checkpoint(path); only that weight file is opened by the loader. Independent reload and streamed-logit comparisons are in verification.json. Original inputs, settings, per-world metrics, all new fitted heads and checkpoint hashes are included. Run fit033.py, panels033.py, trace033.py, boundary033.py, test033.py, extra033.py, anchor033.py, events033.py, replay033.py, guard033.py, stress033.py, paired033.py, calibrate033.py, confirmguard033.py, checkpoint033.py and final033.py with the inherited COG-029 Python environment. The research fits use the parent-training archives; the consolidated inference loader does not.
