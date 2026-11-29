# COG research handoff, 29 November 2026

## Read order

1. `RESEARCH_RECORD.md`: goals, reported sequence, mathematical qualifications, corrections and unresolved hypotheses.
2. `EXPERIMENT_INDEX.md`: source and report directories, with links to each stage.
3. `library-index.json`: exact existing Library archive identities and versions. These are recovery pointers, not a claim that every archive has been independently replayed in this handoff.
4. `KAGGLE_STATUS.json` and `logs/`: timestamped operational observations. Refresh before acting.
5. `CONTINUE.md`: commands, checkpoints, acceptance conditions and current blockers.
6. `workspace-manifest.json`: SHA-256 and provenance status for retained local research files. `workspace-text-snapshot.zip` preserves local text absent from or different to the branch without overwriting canonical code.

## Scope and evidence

The repository snapshot includes the existing implementation and reports from COG-001 through COG-040, including intermediate diagnostics and failed repairs. The source archive and workspace checkpoint archive are saved separately to Library. Older checkpoint/evidence archives remain accessible by the exact identifiers in `library-index.json`; they are not copied into Git as large binary blobs. The manifest records the retained local files, including checkpoints. An existing archive's presence is not a fresh integrity or model-forward-pass verification.

This is an agent handoff assembled from available messages, checked-out files and live API observations. No full raw conversation-export interface was available. Consequently it must not be described as an exhaustive verbatim transcript. The visible user analyses are represented as a chronological research record; original experiment reports are retained unchanged. No unrelated personal memory or private credential content is included.

## Research requirements carried forward

- Diagnose causes with interventions and matched controls before promoting architectural additions.
- Continue iterative experiment campaigns rather than treating one run as a solution. The user asked for roughly 20–50 experiments per substantive search cycle, with at least 20, when execution resources permit. Do not count repeated/duplicate sessions as independent experiments.
- Preserve attention-free autonomous evaluation. Oracle labels, copied states, supplied endpoints and target-conditioned donors are diagnostics, not deployable performance.
- Include matched GQA/attention and relevant GRU baselines. Compare exposure, compute, parameter count and carried state separately.
- Track initialization sensitivity, unfamiliar names/source words, owner confusion, unauthorized revision, acquisition and retention jointly.
- Save code, configurations, split seeds, checkpoint hashes, raw predictions, failure cases and evidence. Do not replace uncertainty with a favorable narrative.

## Current operational issue

Kaggle versions 3 and 4 both train the same six-model campaign and are duplicates. Prefer retaining version 3 and stopping version 4 if it is still running. Do not relaunch either. `kaggle.json` already authenticates API operations; the unresolved issue is that the public cancellation endpoint requires a session ID not returned by the inspected status/kernel APIs. The notebook version number is **not** that session ID. A Kaggle maintainer states this explicitly in https://github.com/Kaggle/kaggle-cli/pull/1170#issuecomment-5256111548 . No ID should be guessed. Browser sign-in was declined in the preceding turn; do not repeat the sign-in prompt without renewed user direction. API credentials are not a browser password.

The user subsequently confirmed use of `kaggle.json`; API reads continue with that authorization. No credential is published in this handoff.
