# COG Standard 001 — S1-P historical-parent factual training pilot

29 November 2026. **Completed pilot; competence and release admission failed.** Exact current-build identity remains unresolved; do not relabel any historical or pilot checkpoint as Standard 001 or Thinking 001. This is a local single-optimization-seed, 256-update development screen. No paid compute, Kaggle submission, official test, production release or thinking-model training. No new trained candidate is admitted. All nine local jobs terminated successfully.

## Provenance and exposure

The exact eight source-locked historical weight tensors (ALG-001 six matched arms and REPAIR-009 HH/U) were strictly loaded and SHA-256 checked; the GRU is from scratch. New AdamW optimizer, not a resumed historical optimizer. Original corpus artifact [15233623638](https://github.com/FPC-effortless/cdl-attention-experiment/actions/runs/46074474292/artifacts/15233623638) recovered; all 8 manifest member digests verified. Original train-only byte tape and historical dev regression windows; no claim of fresh language confirmation. 1,024 train families, 256 held-name familiar families, 128 long-delay and 128 alternate-syntax families with disjoint identity sets. Each has four answers; four families and four 64-target language windows per update. 4,096 fact targets and 65,536 language targets per arm. Loss = answer CE + 0.25 × language CE. The private input archive preserves exact parent weights, data tapes and LOCK.json. The configuration/weights/restart are pinned in each local receipt before terminal scoring. All 9 new safetensors files reloaded strictly; 18,432 terminal factual predictions independently recounted; exact interpreter confirms all 6,144 train and development targets. Audit also recomputes language BPB and counterfactual query switches. No exact restart continuation test; saved restart state is evidence, not qualification.

## Results

Full 256-byte vocabulary unrestricted prediction, not digit-restricted scoring. Pre/post switch = number of families whose answer prediction changes when only the queried owner changes within the same history, regardless of correctness. Every family has distinct required owner values.

| Arm | Familiar answers | Strict families | Long delay answers | Alternate syntax answers | Initial BPB | Final BPB | Owner switch pre/post (out of 256 each) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A0 | 126/1024 | 0/256 | 56/512 | 68/512 | 1.9619 | 2.7051 | 2/0 |
| GRU-scratch | 366/1024 | 0/256 | 149/512 | 50/512 | 43.5675 | 3.9697 | 21/8 |
| HH | 263/1024 | 0/256 | 149/512 | 129/512 | 1.9005 | 2.6167 | 12/19 |
| REPAIR009-HH | 268/1024 | 0/256 | 150/512 | 124/512 | 1.9005 | 2.6190 | 12/17 |
| REPAIR009-U | 111/1024 | 0/256 | 70/512 | 53/512 | 1.8920 | 2.6287 | 0/4 |
| context_address | 269/1024 | 0/256 | 136/512 | 105/512 | 1.9001 | 2.6201 | 27/32 |
| context_joint | 125/1024 | 0/256 | 59/512 | 53/512 | 1.9018 | 2.6110 | 13/20 |
| context_role | 107/1024 | 0/256 | 70/512 | 48/512 | 1.8961 | 2.6181 | 15/15 |
| local_joint | 186/1024 | 0/256 | 144/512 | 67/512 | 1.8925 | 2.5779 | 49/38 |

First-record heuristic 394/1024; second-record heuristic 374/1024; latest-record heuristic 256/1024. All zero strict families. Exact interpreter 1024/1024 and 256/256 on familiar dev; interpreter is a dataset validity control, not a neural architecture. No neural arm beats the first-record heuristic. None meets >=95% strict familiar gate. All eight warm-start arms regress >0.68 BPB on historical language windows, far beyond proposed +0.01 parent regression margin. GRU from scratch is not initialization-matched; its unusually high initial BPB is not comparable to pretrained arms. Warm-start ALG candidates have matched historical pretraining campaign, REPAIR parents separate. This pilot does not establish inherent architectural limitations, nor a useful winner. It reveals a training/representation bottleneck and language forgetting under this objective. Pilot budget and one seed are insufficient for qualification. Different factual syntax from S0; do not interpret S0 and S1 as direct before/after results. Disjoint held names alone do not establish out-of-distribution rule discovery. Delays and alternate syntax share a held-name pool. No selection on these shifts.

## Next controlled experiment

First fix competence and language retention, not architectural promotion: staged one-owner, two-owner, then revision learning with the same raw-input task for all matched controls; separate auxiliary address/value supervision arms (not strict autonomous discovery); compare a new language rehearsal ratio, lower LR and controlled partial freezing under equal exposure, and restore from exact pinned parents. For larger predeclared 1024/4096-update S1-P development continuations, replaying the same tape increases exposure, not distinct information; avoid treating optimization seeds on the same pretrained parent as independent pretraining seeds. New train data and document-disjoint confirmation are required before selecting Standard. Thinking must be forked from a selected Standard checkpoint, with no supplied program/rule/geometry/depth, no task-specific solver, and same-checkpoint recurrent loop on/off matched-budget controls. Autonomous discovery is mandatory. No Thinking experiment or new release created here.

## Custody and Kaggle

Kaggle credential located by Library metadata; no credential materialized or included, no login, network DNS fails, no Kaggle job submitted; GPU compatibility untested. Private input ZIP is a reproducible launch package for authorized agents; do not share private weights or language excerpts publicly. The source/code/config/report/summary will be appended to the existing draft PR #149 branch. Full outputs and private input bundle remain in the user's Library. Earlier LR-001–008 handoff (PR #148), COG-040 historical handoff and S0 prior archive remain unchanged. This is technical evidence and chronology, not a verbatim conversation transcript.
