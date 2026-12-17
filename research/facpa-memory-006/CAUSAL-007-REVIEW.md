# FACPA-007 / next Veritas research admission draft

Status: REVIEW_REQUIRED. This is not a signed or approved TrainLab contract.
No independent reviewer, adequacy approval, Forge text qualification, or promotion is asserted.
The 007 checkpoint audit is descriptive, retrospective and unassessed, with no fitting.

## Competing hypotheses
H1: Uncalibrated memory reads add noise. Suppressing the bank read improves held-out answer loss.
H2: Local mixing / COG relay explains apparent advantage. Forced local-only inference preserves performance.
H3: Persistent bank improves some distant questions but pooled effects hide them.
H4: Teacher-forcing and the small evaluation panel obscure the effect.
No architecture redesign or continued answer-weighted training is justified by one seed.

## Frozen audit
Existing seed-17 checkpoints, exact archived hash verification, no retraining. SQuAD revision 7b6d24c440a36b6815f21b70d25016731768db1f.
Forty questions maximum per byte-gap stratum: 0–127, 128–255, 256–511, 512–1023, 1024–2047. Gap is from the end of the last case-insensitive exact answer occurrence to the context boundary. Questions repeating the answer are excluded. Context and question must fit original 2048-byte model. Selection hash ordered; one passage and at most two questions per article per stratum. Public validation, not independent test.
Compare intact, erase at boundary, no bank read (zero recall output throughout), forced local-only mixing (blend=1 throughout). Last two only for FACPA. Erase-at-cut on no-bank controls should be null. Report byte-weighted loss and question-mean paired changes; article-cluster bootstrap intervals are descriptive. Teacher-forced exact is not generation accuracy.
Gap excludes direct local access at cut, not indirect COG or layer relay. Intact vs local-only is an inference intervention, not a separately trained no-bank baseline. Checkpoints have unequal exposures: cross-architecture scores cannot establish a matched-quality advantage.

## Next prospective experiment, pending review
- Preserve all existing results; do not extend the existing focused objective.
- Include ordinary FACPA, matched trained local-only FACPA, ordinary pure COG and full GQA; matched corpus tape, exposure, shared initialization, optimizer, tuning budget. Train local-only using a disabled persistent read from step zero; retain the original parameter budget, report inactive parameters.
- Introduce memory-dependent training as a separate arm. Ordinary language objective remains primary. Counterfactual examples pair identical query and local suffix with distinct earlier evidence/answer; audit leakage and ambiguity, and label constructed transformations separately from authentic corpus.
- Prefer intact answer CE + contrastive earlier-evidence binding; optional bounded erasure margin with detached erased loss (avoid training the model to intentionally fail on erased input). Include no-auxiliary-loss control. Report base LM degradation separately, no weighting chosen on held-out panel.
- Sample independent article groups with held-out exact answer and long horizons; evaluate free generation plus teacher forcing, bank-only interventions and corresponding COG-state intervention. Test state restoration, 2K/8K and measured inference separately.
- Review 25M byte fixed-budget comparison and 100M extension separately; no convergence/capacity claim, no full model shrinkage. Require multi-seed matched complete exposures.
- Freeze train/validation byte and row identities, actual source terms, document group leakage controls, selection tape and independent verification. Forge's current temporal release is not a raw-language adapter; do not fabricate timestamps or permissions.
- TrainLab contract needs four dimension evidence summaries (model size, duration, dataset, regime), actual input hashes and executed counters, and genuine distinct reviewer signoff. This draft must not be inserted as an approved contract.
- Existing Veritas admission blocked as expected. No new scientific training workflow may silently bypass this gate.
