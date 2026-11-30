# THINK-HH-U-008D — frozen candidate validity diagnostic

**Verdict: HOLD.** Four-bank query/read BCE gives a modest benefit on familiar syntax with held owners, but is nearly matched by read+confidence without the explicit query vector. Eight-bank BCE loses to fixed affinity mixing. Candidate correctness is not a provenance certificate; no autonomous evidence verification, stopping or full-thinking promotion.

## Evidence
- 290 inherited 007 hashes verified; six joint hard-CE/no-KL endpoint weights strict-loaded, 6,144 archived top1/all prediction values exactly reproduced.
- 24 new scorer fits, 192 × 128 answer presentations per fit = 589,824, 5,633 parameters/scorer. Frozen writer/router/decoder. 9,216 mutually disjoint new final tables, excluded all available 007A/B tables; 18,432 parser-checked target values. Earlier 005/006 full collision check not performed.
- 1,032,192 new stored prediction/diagnostic values exactly replayed on fresh model loads; 811,008 prediction/diagnostic values involved in independent NumPy metric recount. Same experimenter; no external validation.

## Primary held-owner 8-record original syntax
256 independent worlds, each shared by three parent seeds; denominator 768 per configuration. Full-vocabulary argmax.

| Measure | Four banks | Eight balanced banks |
|---|---:|---:|
| Original top1 | 600/768 | 645/768 |
| Fixed top2 | 667/768 | 689/768 |
| Fixed all | 677/768 | 689/768 |
| Max candidate confidence | 689/768 | 584/768 |
| Confidence-only learned BCE | 686/768 | 674/768 |
| Read+confidence BCE | 693/768 | 673/768 |
| Query/read BCE | 694/768 | 670/768 |
| Answer mixture CE | 690/768 | 686/768 |
| Any-correct-bank ceiling | 733/768 | 748/768 |

Four-bank full minus fixed-all +2.21 pp, paired world bootstrap 95% [0.52, 3.91] pp conditional on three inherited seeds; full minus read+confidence +0.13 pp [0, 0.39]. Eight-bank full minus fixed-all −2.47 pp [−3.78, −1.17]. Full BCE is not promoted. All panels and intervals in SUMMARY.json and INTERVALS.json.

## Stopping and counterfactuals
- b4: full scorer 676/768 original-and-counterfactual strict pairs, fixed all 654/768. Offline .95 early-stop full 6/867 wrong, 2.327 mean reads; fixed confidence 25/1203 wrong, 1.651 mean reads. No sparse execution or latency measurement.
- b8bal: full scorer 650/768 original-and-counterfactual strict pairs, fixed all 671/768. Offline .95 early-stop full 12/525 wrong, 5.608 mean reads; fixed confidence 27/1171 wrong, 2.665 mean reads. No sparse execution or latency measurement.

## Reproduction
Requires exact COG_THINK_HH_U_007A_C_EVIDENCE.zip, extracted in a directory with work/ and SHA256SUMS.json. Set COG007_DIR to its work/ absolute path (default points to local intake). 007 source files are dependencies; no modification. In a clean copy, run `python run008.py prep`, `python run008.py b4`, `python run008.py b8bal`, `python audit008.py` (single-thread BLAS). The provided completed directory includes tapes/ and runs/; move those out before reproducing training, or run audit only. Same-model reload replay is not independent scientific replication. No optimizer state retained for 008 scorers, no paid compute, no GitHub/Library mutation. The original tool launch with a streaming terminal failed before execution, so final experiment ran synchronously; no incomplete fits counted.
