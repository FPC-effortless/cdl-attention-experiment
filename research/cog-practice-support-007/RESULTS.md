# Practice schedule and finite-support results

Three seeds in each row. Training columns count distinct grids per fit and sum across seeds. Held grids are reused across fits. The ever column refers to success immediately after a practice update. The lost column counts transitions from a successful post-update test to an unsuccessful pre-update test at the next visit. Its denominator is the number of such revisits after success.

| Model | Schedule | Symbol ever /24 | Symbol final /24 | Symbol lost / revisited | English ever /24 | English final /24 | English lost / revisited | Held symbol /576 | Held English /576 | Three variables /144 | All eight answers /144 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C | consecutive | 6 | 4 | 5/78 | 0 | 0 | 0/0 | 7 | 0 | 60 | 0 |
| C | spaced | 0 | 0 | 0/0 | 0 | 0 | 0/0 | 0 | 0 | 24 | 0 |
| C | full_pass | 5 | 4 | 10/23 | 0 | 0 | 0/0 | 13 | 0 | 48 | 0 |
| GQA | consecutive | 23 | 6 | 24/487 | 23 | 7 | 26/422 | 7 | 3 | 94 | 0 |
| GQA | spaced | 23 | 17 | 56/294 | 6 | 2 | 9/22 | 51 | 1 | 99 | 0 |
| GQA | full_pass | 24 | 24 | 42/180 | 13 | 7 | 44/110 | 93 | 0 | 89 | 1 |
| GRU | consecutive | 5 | 5 | 7/62 | 0 | 0 | 0/0 | 7 | 0 | 44 | 0 |
| GRU | spaced | 3 | 1 | 7/14 | 0 | 0 | 0/0 | 3 | 0 | 12 | 0 |
| GRU | full_pass | 8 | 4 | 14/57 | 0 | 0 | 0/0 | 18 | 0 | 30 | 0 |

## Interpretation

COG never produced all four correct English answers immediately after any measured update. Consequently this experiment has no successful English revisits from which to estimate forgetting for COG. Consecutive practice gave GQA immediate success on 23/24 English grid–seed combinations, with only 7/24 correct at the end and 3/576 correct on held grids. In symbolic full-pass practice, COG lost correctness before its next visit on 10/23 previously successful opportunities. All 13 held symbolic successes for full-pass COG came from the same seed. GQA ended with all 24 practiced symbolic grids solved under full-pass and reached 93/576 held successes. These observations distinguish acquisition, loss of demonstrated behavior and transfer under the tested budget.

On 144 cube–seed evaluations for each COG schedule, all three input coordinates affected the model's argmax somewhere on 60, 24 and 48 cubes respectively; zero cubes had all eight native answers correct. A separate evaluation of three hash-verified archived repair checkpoints found all three coordinates relevant on 0, 12 and 12 of 48 cubes per seed, with zero fully correct cubes for each. For archived seed 9769, 1,945 partial variable–table cases contained at least one unchanged edge and no observed positive witness despite a real dependency in the completed model table. These are overlapping finite enumerations, not independent trials.

The next discriminating test is an English-only acquisition curve for COG and GQA with the same facts, then the same prompts with controlled changes in name-to-digit separation and distractors. This can locate the first difficulty at which immediate binding fails. Any conclusion about an internal memory component requires a separate state intervention.
