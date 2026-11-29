# Research record and claim boundaries

Numbers in the historical chronology below are recorded from the visible research discussion unless specifically identified as checked against a source report. Preserve their original denominators and task definitions. This document is not an independent reproduction of all these experiments.

## Objective and competing explanations

The user wants COG to learn factual content, retain facts across people and revisions, bind unfamiliar names/source words, and generalize beyond a training template without shortcuts. The repeated request was to find the cause before adding a mechanism, and to iterate substantial algorithmic searches rather than stop after a single test. The motivating alternatives were insufficient capacity/training versus defective contextual information flow. These need not be mutually exclusive.

The initial 28 November update reported TRACE-007 8/36, structural search 32/48, routing 67/96, semantic transfer stage 1 18/36. These are historical counters, not current run states. Matched SS seeds 9601/9629 reported BPB 2.05824 versus HH 2.06219, four-key retrieval 25% for both, earlier knowledge 28.13% versus 22.40%, and held counterfactual pairs 0/76 for both. Better language loss alone did not establish factual retrieval competence.

Historical workflow references:
- https://github.com/FPC-effortless/cdl-attention-experiment/actions/runs/46171359964
- https://github.com/FPC-effortless/cdl-attention-experiment/actions/runs/46117748129
- https://github.com/FPC-effortless/cdl-attention-experiment/actions/runs/46074474292
- https://github.com/FPC-effortless/cdl-attention-experiment/actions/runs/46163279981

## Early mechanism search through COG-026

The discussion isolated write interference, weak transfer to unfamiliar names and sources, and initialization sensitivity. Causal replay raised one score from 94 to 338/960 while the best trained repair reached only 115/960. These are different kinds of evidence. Address separation reduced downstream scores 87→70 and 256→198. Reopening a stalled write gate from 0.0012 to 0.764 still gave 0/320 after 256 updates. That rules out gate closure as a sufficient explanation under that intervention, not every possible role of gates in learning.

All-four-person training traded earlier recall 372→206 for later recall 196→256. Fresh-name transfer remained weak, including a reported strict 0/960. COG-022 contextual-write evidence motivated tests of whether context reaches the write pathway. Subsequent reports examined rule retention and compositional binding: nearby unfamiliar source words 70/576 versus familiar 323/576, with distant-rule restoration reaching 66/576 on unfamiliar sources. These results distinguish rule availability from source binding on those panels.

Suggested mechanisms included key-space utilization diagnostics, asymmetric address regularization, novelty-dependent gates, a persistent source register, decoupled write/retention gates and role–filler comparison. Biological analogies to hippocampal pattern separation, PFC working memory and neuromodulation were hypotheses, not demonstrations of literal brain-equivalent circuitry.

## COG-027: endpoints and sparse addresses

At supplied word endpoints, the shared cosine comparator distinguished 384/384 pairs with a mean advantage 0.204. Autonomous loading fell to 24/384 ranking accuracy. Supplying both load and compare endpoints raised reversals 3→60/384; inverted comparison gave 0. Correct endpoint discrimination did not establish successful downstream recall. Sparse addresses reduced cross-owner interference 0.308→0.176 but also intended-owner energy 0.681→0.424. Preserve both effects.

## COG-028: unauthorized gain, not just address

The reported intervention sequence was 60→229→287→311/384. Replacing address alone gave 53, and the rejected fact still had write gain about 0.52. The autonomous delimiter accumulator, signed write control and sentence reset improved revised-person accuracy 33→167/288 and strict all-16 episodes 4→23/144. Comparator mute/sign flip reduced 167→2/1. Gain supervision alone 35 and accumulator alone 33 did not reproduce the combined gain. Seven-letter first-edit minimal pairs ranked 288/288 yet autonomous recall was 9/288; accepted/rejected gains 0.78/0.73 showed poor calibration. Widely distinct seven-letter words reached 126/288.

## COG-029: geometry and calibration jointly matter

The accumulator used equal-weight positionally rotated bytes, not exponential first-byte forgetting. First-byte double weighting and hard-negative training were part of the selected repair. Seven-letter first-edit reversals rose 14→191/288 and unseen nine-letter sources reached 160/288. Gate-only transplant gave 77; repaired encoder with old calibration gave 73. Together they gave 191, distractor cosine 0.891→0.628 and rejected gain 0.749→0.124. Middle edits 151/288 remained below first 191 and last 210. In 93/144 worlds all revised-person answers were correct, but 79 of these still missed another person's answer. Oracle timing improved target 191→197 and strict worlds 14→27. These motivated temporal pre/post/write-suppressed replay.

## COG-030: acquisition failures precede retention failures

Of 371 wrong answers in the diagnostic partition, 252 were immediately wrong at acquisition; 150/252 were recovered by disabling comparator sampling during later ordinary Log facts. Forced gain plus read-aligned address made 1,152/1,152 later-person answers immediately accessible on that controlled panel. This is evidence of local representational feasibility under intervention, not a proof of unlimited memory capacity. Strong later writes improved the last-person final score 393→556/576 (576 with alignment) but reduced revised-person reversal 191→108/288 (72 with alignment). Subsequent matrix writes caused 92 classified losses; suppression recovered 89/92.

## COG-031: scope/protection trade-off

Fresh A scope-only acquisition 801→967/1,152 came with reversals 175→143/288. Protection-only gave acquisition 832 and reversals 188. A half-strength combination on Fresh C gave acquisition 783→882, reversals 168→181 and strict worlds 16→24. Its reversal interval −2 to +28 did not establish a guaranteed gain. Replacing Log with Note caused a dramatic collapse, motivating spelling versus length and state-based occupancy tests. The claim that this alone proved lexical overfit or byte-offset failure was provisional and revised by COG-032.

## COG-032: register corruption from assertion headers

Tag 195/288, Log plus extra space 182 and no marker 184 survived; Note with compensated offset remained 0. Changing only last assertions preserved 185, first assertions collapsed to 0. Copying the trusted register recovered 117, copying the fact matrix 0. Blocking both register loading and comparator sampling at first Note colons recovered 188. Read-direction occupancy AUROC 0.47–0.56 was poor; write-key energy AUROC 0.82–0.86 was better but arrived too late to prevent register corruption. Direct endpoint supervision transferred to Note/Memo/New fact and unseen lengths while full-model marker randomization failed in the tested run. Different panels in the thread used different broad-checkpoint counts; compare within a named panel, never substitute one as another. Fresh C endpoint repair traded reversals 181→147 while strict worlds 24→27.

## COG-033: endpoint specialization and rollback

Note overwrote the register in 576/576 traces; 560 had held the correct rule source just before. Restoring only comparator sampling from COG-031 recovered Fresh C to 178/288; restoring loading alone gave 149. A selected detector matched Fresh C 883/181/24 versus 882/181/24 while transfer counts included Note151, Memo161 and New fact143. It weakened Desk62 and Local file26 versus broad-reference Desk138 and Local file130. This established a named-benchmark win with an open-marker generalization cost, not a universal scope detector.

## COG-034: different header failures, passage-wide gains

Desk caused no register changes (0/576) but gains on ordinary facts fell to 0.02/0.01. Blocking early comparator sampling restored gain0.77 and reversals62→213/288, yet strict remained1/144. Local file corruption was a whitespace-triggered load of Local in384/576, not lowercase file (0/576); Local note reproduced it. Transplanting all five digit gains restored strict worlds20/144 on Desk and25/144 on Local file. Direction/payload-only transplants did not. This supports gain scheduling as the causal lever in those interventions, not the claim that directions and payloads can never matter. Leave-one-marker-out folds exposed brittle context learning. Learned gain prediction improved unseen headers but reduced Fresh C181→155.

## COG-035: directive scope, non-digit drift, remaining trade-offs

Locking after sentence1 failed0/96 with moved/superseded directives. Directive-conditioned reopening preserved Fresh C181/288 and24/144 and reached15/96 and27/96 on moved/superseded directives. Oracle assertion scope increased acquisition883→1010/1152 and strict24→31 but reduced reversals181→159. On Daily memo, digit-gain transplantation restored14/25 strict (16/25 with digit directions/payloads), whereas first-layer matrix copy at question time recovered23/25. Off-digit drift remained relevant. On a32-world Weather report panel, selective COG-035 reached81/192,14 strict versus COG-0330/192,0 strict, broad03269/192,12 strict and03478/192,8 strict. These finite-task results do not prove key-space crowding is the sole cause or that every causal link has been resolved.

## Retrieval SCALE-002A and COG-036

The historical nine-pass comparison used3.6M scored targets per model, three seeds9503/9517/9533, twelve trained confirmation models. Reported audit paired means:1M COG77.11%,1M GQA94.99%,8.8M COG72.99%,8.8M GQA89.97%. Individual seed percentages: COG1M87.60/69.50/74.23; GQA1M90.50/97.17/97.30; COG8.8M79.07/65.70/74.20; GQA8.8M97.57/83.23/89.10. The small GQA baseline qualified in every seed; large GQA failed in two. Larger-model architecture-specific conclusions were therefore not admitted under the protocol.

Reported aggregate diagnostics in the same order (COG1M,GQA1M,COG8.8M,GQA8.8M): per-query93.23/98.09/91.86/96.02%; complete-family76.42/92.91/72.10/85.47%; changed-prediction sensitivity96.79/97.40/97.70/94.41%; unaffected stability86.27/95.84/82.99/92.68%; all-eight66.33/91.03/59.97/82.73%; NLL0.30420/0.06969/0.35655/0.13707. Absent-value share among wrong predictions was76.44/10.17/84.06/0.84%.

The thread states the final archive integrity, twelve prediction hashes and36,000 records were verified previously, without rerunning forward passes. That prior verification is not repeated by this handoff. Workflow: https://github.com/FPC-effortless/cdl-attention-experiment/actions/runs/46236447824 . The supplied material distinguishes old native baseline from later byte-specific repair circuits.

## COG-037: optimization, payload, and seed heterogeneity

Seed9517 low LR0.003→0.0005 reduced clipped updates775/782→55/782 and improved paired68.07→81.87% in one pass. Payload32 improved three-seed paired to85.31%, +54/9000 over the low-LR control (conditional interval+28 to+81); address96 gave84.61% with no gain. Absent counts1182→1120. Suppressing unrelated writes gave absent87→3 (9517),36→9 (9503),107→106 (9533). The last aggregate concealed error turnover, clarified in038. Copy fidelity in byte passages showed absent709→329/11520 (6.15→2.86%) from033 to035, but2093 wrong-other-current values remained.

## COG-038: readout context and unequal-exposure near parity

Checked against `cog-target-write-038/RESULTS.md` and `CAUSAL_RESULTS.md` in the pinned branch. Seed9533 already had target gains0.992/0.875. Unrelated-write suppression corrected82 original absent outputs while creating84 new absent outputs; unchanged aggregate absent count was not absence of causality. Matrix+upper-recurrent donor replacement gave1536/1536 and1535/1536 on repeat. It is a target-informed oracle. Forcing write keys to native question keys gave11/1536 and13/1536, showing that naive geometric alignment can be destructive.

After18passes, COG audit8493/9000=94.37%, fresh8474/9000=94.16%. GQA9pass fresh8515/9000=94.61%. Conditional paired fresh difference−41, interval−98 to+22. This is failure to detect a difference under that comparison, not proof of equivalence. Tenth-pass payload-width comparison gave7983→8192, +209/9000 (177 to243.625). COG's full-family result8338 versus9pass GQA8203 did not settle an equal-exposure comparison.

Byte bridge: frozen035 correct8560/11520, other-current2093, absent329, reversals600/1440, strict97/720. Fitted payload8:8564/2122/319/609/92. Fitted payload32:8578/2107/308/611/95. Other-current width effect interval−38 to+7 did not establish a repair.

## COG-039: equal exposure reopens the gap

Checked against `cog-equal-budget-039/RESULTS.md`. Both small architectures18passes/7.2M scored targets. Fresh COG94.16% versus GQA97.42%, audit94.37% versus97.70%. Fresh COG−GQA difference−294/9000, conditional paired interval−345 to−243. Audit difference−300, interval−349 to−251.375. Fresh all-eight counts8338 versus8615. The updated result supersedes the broad statement that COG-038 resolved the symbolic deficit.

Frozen byte owner-key replacement at layer1:8560→9190/11520,1077 repairs and447 newly broken answers. Negative/zero read controls296/2962; layer2 replacement8547. Learned alignment weights0/0.1/1.0 gave total correct8387/8468/8793, wrong-other-current2061/2091/2105, absent518/418/180, reversals599/601/576 and strict84/89/114. Stronger alignment improves some metrics while harming others. No blanket promotion follows.

## COG-040: ongoing Kaggle continuation

Six large COG/GQA models continue9→18passes under the lower LR and payload32 protocol. The original submission had an input attachment/startup issue; v2 was saved without execution under a GPU session cap. Retrying v3 worked. A v4 notebook-format retry was also submitted after interpreting an earlier NotJSONError, creating a duplicate. Both verified18 inputs and2T4 GPUs each. Live first-epoch counts agree. Preserve this operational error; do not count it as independent evidence. Refresh `KAGGLE_STATUS.json` and download final outputs when available. No final large-model conclusion is claimed in this record.

## Mathematical qualifications for future agents

For a delta-style write `M' = M + g (v - M k) k^T`, the change seen by a fixed query is `Δ(Mq) = g (k^T q)(v - Mk)`. This identifies an interference pathway. In multilayer recurrence, queries, gates and payloads can also change; the identity does not by itself explain every decoded error. Use the actual source update, not an assumed plain additive approximation.

The retention product `Δr_T = (∏g_t) ⊙ Δr_t0` is exact only when gates and injected terms are shared between compared trajectories and the recurrence has that affine form. Nonlinear/coupled recurrent effects add terms. For fixed g0.91 and47steps the product is approximately1.2%; this does not describe the equal-weight positional byte accumulator used in029.

Normalizing sparse keys restores norm, not read/write alignment. Intended overlap is1 only when normalized query and write key coincide. A general O(s/d) overlap statement requires a specified support and sign distribution. Projection against all protected read queries needs their span/Gram system; one rank-one projection onto a summary cannot in general protect all independent owners. If target direction lies in the protected span, exact preservation and a nonzero target update conflict. These are testable geometry constraints, not claims that current training learned the optimal solution.

High counterfactual sensitivity measures answer changes, not necessarily correct factual changes. Absent-from-passage predictions can arise from blended payloads, biased decoding, target failure or context/readout mismatch. They do not prove additive blending without intervention. Conditioning an error percentage on being wrong can also move as total error rate changes; report absolute absent rate alongside the conditional percentage.

Low retrieval energy is not a sufficient classifier of failed writing, and normal energy does not prove correct content. A failed large baseline is compatible with undertraining/optimization issues but does not prove them. Increasing hidden width with fixed memory and one training schedule does not prove width can never help. Oracle success on a finite panel does not rule out capacity limits elsewhere. Benchmark-specific write-control circuits are not yet general natural-prose QA competence.

All uncertainty intervals cited from these reports condition on the tested checkpoints/seeds unless the original method says otherwise. A world-resampling interval does not estimate variation across new initializations. Preserve failed repairs, broken-answer counts and full vocabulary evaluation when comparing new candidates.
