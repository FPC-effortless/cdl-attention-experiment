# COG-LR-006 — Hidden geometry and reasoning depth

## Verdict
Retain the frozen supervised LR-005 evidence accumulator, variable-size constraint-consistent hypothesis sets, and continuous COG executor. Reject the fixed top-four geometry-selection gate. Active query-targeted acquisition with larger demonstrations gives 2042/2048 exact synthetic solutions; this is not a learned end-to-end reasoning result or equal-evidence/compute advantage.

## Scope and provenance
78/78 LR-005 input manifest entries verified from the existing local workspace; train/test rule identities and geometry pair identities disjoint (163/55 essential rules, 20/8 geometry pairs). Eight Moore-neighborhood offsets, 28 canonical two-offset pairs, 256 possible Boolean operators and hidden depth 1–8 (57,344 full hypotheses). Two 4x4 one-step input-output demonstrations and one 4x4 unknown-depth input-output demonstration; query sizes 6/8/12. 2048 episodes, 256 per depth. All inference candidates include all 256 rules, all 28 geometries, all eight depths, not only the held-out subset. Uniform-hypothesis modal query output with lexicographic tie-breaking is a specified decision rule, not a proven Bayesian-optimal strategy under the generating distribution.

## Exact search reference
| Condition | Correct | Unique query outputs | True hypothesis retained |
|---|---:|---:|---:|
| All hidden | 1354 | 971 | 2048 |
| Geometry given | 1423 | 1028 | 2048 |
| Depth given | 1804 | 1654 | 2048 |
| Random additional 4x4 demonstration | 1564 | 1233 | 2048 |
| Entropy-selected additional 4x4 demonstration | 1803 | 1612 | 2048 |

All denominators 2048. The geometry-provided/depth-provided controls reveal hidden labels only for diagnosis. Active strategies request on 1077 initially nonidentifiable episodes, use eight candidate grids and two response types (single-step vs same unknown depth), and obtain truthful environment feedback only on the chosen option. Base mean 26.3535 hypotheses, 1.6611 geometries, 2.7842 depths after demonstration checks. 947 episodes have a unique remaining depth; 1101 do not. Exact one-step consistency alone retains a mean 3.4995/28 geometries (max 28), 1608/2048 retain at most four. This reduction is a candidate-count metric, not end-to-end measured latency.

## Learned consistency rankers
12 newly trained models (4 families x 3 seeds), 320 AdamW updates x 128 sequences per run, 491,520 total presentations. Within each seed identical training stream and consistency labels across families. Training uses single 4x4 example, balanced true/random candidate selection (actual positive label prevalence need not be balanced). Test uses two examples and held-out geometry/rule identities. Different module parameter counts, no claims of parameter/FLOP matching (associative 2123, GRU 1871, cross-attention 3593, DeepSets 2153). Top-four screening, followed by exact verification of retained candidates, yields mean recall/accuracy (three seeds): associative 24.06%/16.55%; GRU 17.17%/11.49%; cross-attention 26.04%/18.38%; DeepSets 83.33%/57.11%; random 14.70%/10.69%. None pass preregistered >=95% recall and <=2 percentage point accuracy loss at k<=4. Screening outcomes computed by filtering already enumerated hypothesis sets, equivalent to restriction before exact verification; not a measured speedup. Binary classification accuracy is affected by class prevalence shift (test only 12.50% positive), so ranking recall is primary.

## Frozen evidence transfer
All three LR-005 supervised associative accumulator seeds reconstruct all 57,344 candidate tables each (172,032/172,032 overall, all 6144 complete episode table sets). The accumulator is a separately trained module, not the whole native COG backbone. No new training. Ranking by consistency and completeness exactly matches the exact consistency baseline. k=4: 1755/2048 true retained, 1221/2048 correct, 15 apparent-unique but incorrect; k=8: 1957/2048 true retained, 1324/2048 correct, 10 apparent-unique wrong; k=28 full sets and 1354 correct, no false unique. Preserve all noncontradictory geometries rather than impose fixed beam. All full reference unique outputs are correct by retained truth and consistency.

## COG continuous replay
Uses previously serialized HH/U rule-slot vectors from LR-005 and all six LR-003 terminal-supervised decoders (three each). Does not retrain or re-ingest all raw grids through the native backbones. Given selected geometry, rule and depth, continuous Bernoulli-state neighborhood composition achieves 2048/2048 agreement with selected operator in each of 12 policy/backbone/seed runs (base and 4x4 entropy policies), 24,576 total. Correct answers per run 1354 and 1803 respectively. The selection and memory addressing are engineered. No larger-probe neural replay completed in this cycle; its 2042 result is exact symbolic reference only.

## Larger probe extension
Post-primary diagnostic on same 2048 episodes, not an independent confirmation set. Fixed seed 60605 selects separate candidate grids of sizes 6 and 8. All methods request one extra oracle output on the same 1077 initially ambiguous episodes. Query-targeted acquisition maximizes the sum of the most populous query-answer groups within predicted response partitions, using only candidate predictions, not the true answer. Entropy acquisition maximizes response entropy. Larger probes have higher observation/computation budget.
| Extra size | Output cells total | Random | Entropy | Query-targeted |
|---|---:|---:|---:|---:|
| 4x4 | 17232 | 1564/2048 | 1803/2048 | not tested |
| 6x6 | 38772 | 1764/2048 | 2021/2048 | 2031/2048 |
| 8x8 | 68928 | 1772/2048 | 2032/2048 | 2042/2048 |

8x8 targeted: 2031/2048 unique answers, all 2048 true hypotheses retained. Depth 8: 253/256 correct vs base 112/256. Best result is exact algorithm with interactive feedback, not an ARC-AGI score. Remaining 6 mistakes arise from modal selection within ambiguous hypothesis space. No direct BDH-CQ benchmark or hardware speed comparison. Larger probes have four times the observed output cells of 4x4 probes, and more candidate simulation cost. 

## Independent audit
Separate coordinate-index/bit-extraction implementation audited all 2048 targets and original demos, 10,240 primary selections (including demo consistency), 64 independently enumerated full hypothesis sets, 24,576 continuous output arrays, 184,320 screening records (rank recall, nonempty and false-unique bookkeeping; 3238 selected outputs independently sampled), 12,288 extension selections. Initial audit was interrupted to cache compressed arrays; complete rerun passed. See audit.json/log. Audit does not independently enumerate every extension's candidate set, nor establish general intelligence.

## Next experiment
Learn query-targeted evidence acquisition and adaptive halting without access to full exact hypothesis sets, with exact baseline kept as verifier; compare equal observation-cell and compute budgets. Test larger offset dictionaries, composition of independently learned rules, noise, and independent held-out families. Then official ARC-AGI-style static evaluations without oracle-generated feedback; 10M-scale and directly matched recurrent-depth Transformer/BDH-CQ-style controls remain outstanding. No repository writes or remote uploads.

## Reproduction
CPU only; Python/NumPy/PyTorch versions in environment.json. From archive root: cd cog_lr_006; run geometry006.py, rank006.py, eval006.py, replay006.py, probe006.py, audit006.py in order. Source/checkpoints from earlier cycles included at expected sibling paths. Outputs and logs provided. Verify archive SHA256SUMS from archive root. Raw data are synthetic.
