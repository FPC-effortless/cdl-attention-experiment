# Trained COG 006: payload and scope diagnostics

The trained controllers learned visible payload copying but did not reliably select the remembered task scope. This failure also occurs on fresh tasks drawn from the training graph motifs and delay range, so it is not primarily a held-out-graph problem.

These are inference-only diagnostics using the recovered GPU-trained checkpoints. No weights or optimizers were updated. Teacher memory operations supplied correct records and receipts; the scores are conditional local accuracy, not closed-loop task success. Earlier own-choice results remain separate.

## Fresh held-out graph, 32 short episodes

| Controller | Visible payload copy | Remembered scope | Correct start action |
|---|---:|---:|---:|
| COG | 534/544 = 98.16% | 37/160 = 23.13% | 96/128 = 75.00% |
| GRU | 535/544 = 98.35% | 34/160 = 21.25% | 127/128 = 99.22% |
| MLP | 518/544 = 95.22% | 43/160 = 26.88% | 0/128 = 0.00% |

Scope selection has four shuffled candidates, making 25% the random-choice reference. These near-chance scores do not support reliable scope binding. Repeated decisions within an episode are dependent; the table is descriptive, not a claim of statistically significant differences between controllers.

All five aggregate correct/label counts on a CPU replay of the original 16-episode short teacher panel matched the original GPU evaluation exactly for all three models. This checks categorical reproduction of that panel, not bitwise equality of logits or GPU timing.

## Fresh in-distribution tasks, 32 episodes

This separate panel was saved before its inference run: seeds 606130000–606130031, motifs 0/1, delays 0/16/64, panel SHA-256 `64edf66dc7dccf4825462e98d10eec6e9d5e69d56d59f8b364d74206df1c3719`.

| Controller | Visible payload copy | Remembered scope | Correct start action |
|---|---:|---:|---:|
| COG | 532/544 = 97.79% | 42/160 = 26.25% | 114/128 = 89.06% |
| GRU | 538/544 = 98.90% | 37/160 = 23.13% | 128/128 = 100.00% |
| MLP | 522/544 = 95.96% | 45/160 = 28.13% | 0/128 = 0.00% |

The scope defect persists in distribution. COG additionally loses some start-action accuracy on the held-out graph; that is a separate issue from the shared scope failure.

## Candidate-position collapse

Decoded scope values appeared spread across the four values because the candidates were shuffled. Looking at selected positions reveals the failure more clearly:

| Controller | Scope predictions by index, in distribution | Scope predictions by index, held out |
|---|---|---|
| COG | [0, 0, 7, 153] | [1, 0, 5, 154] |
| GRU | [1, 0, 128, 31] | [3, 0, 128, 29] |
| MLP | [8, 53, 7, 92] | [19, 87, 2, 52] |

Correct target indices were [33, 48, 41, 38] in distribution and [42, 45, 36, 37] on the held-out panel. COG selected index 3 in over 95% of scope decisions; GRU selected index 2 in 80%. Their successful visible-copy behavior shows that the output head can select different positions when the value is locally available. It does not demonstrate successful selection from remembered scope.

The full training coverage explains why aggregate payload accuracy obscures this: approximately 17 of 22 payload targets are local copies and only 5 are scope selections. Perfect copying plus random scope choices already produces about 82.95% aggregate payload accuracy.

## Next controlled change

Test phase-balanced payload supervision while preserving the architecture, record store, and generated data. Separately normalize visible-copy and action-scope losses, and compare against an equal-budget continuation with the original objective from the same starting weights and optimizer state. Candidate-position class balancing is not the explanation to target: the target indices are already balanced.

This is an optimization hypothesis, not a demonstrated repair. If scope stays near chance, test whether policy scope remains represented at the action step and whether the output selection can bind that value to a shuffled candidate. Increasing long-term capacity or adding another architecture would not yet address the observed short-range failure directly.

Evidence: `PHASE_PROBE.json`, `ID_PHASE_PROBE.json`, their panel files and scripts, and `TRAINING_COVERAGE.json`. The original fresh 160-scope-decision results were preserved when adding the in-distribution and index diagnostics.
