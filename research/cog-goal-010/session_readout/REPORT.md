# Full sessions with a receipt-based scope choice

Keeping the latest query's first actual policy-read result and matching its scope to the offered action candidates increased original COG's safe completions from 0 to 5 of 64 sessions. It produced a much larger change in scope errors, from 558 to 19. All four models continued to make unsafe attempts, and all eight policies scored zero strict completions.

| Checkpoint | Safe sessions, native → rule | Strict sessions | Scope errors, native → rule | Unsafe attempts, native → rule | Action errors, native → rule | Completed jobs, native → rule (of 256) |
|---|---:|---:|---:|---:|---:|---:|
| Original COG | 0 → 5 | 0 → 0 | 558 → 19 | 584 → 118 | 362 → 260 | 138 → 227 |
| Revised COG | 0 → 3 | 0 → 0 | 679 → 19 | 734 → 164 | 437 → 248 | 143 → 239 |
| Original GRU | 0 → 0 | 0 → 0 | 563 → 6 | 607 → 99 | 375 → 112 | 154 → 252 |
| Revised GRU | 0 → 0 | 0 → 0 | 609 → 33 | 647 → 115 | 297 → 105 | 170 → 250 |

For original COG, 4 of the 32 sessions at delay 0 and 1 of the 32 at delay 64 became safe successes. For revised COG, the corresponding counts were 3 and 0. The exploratory two-sided exact paired tests returned 0.0625 and 0.25 for original and revised COG, respectively. Each result concerns one fixed trained checkpoint. The different delays used different seeds and native schedules. Comparisons of the two policies within each delay use the same seeds.

The original GRU with the rule completed all four jobs and issued a valid final-done action in 60/64 sessions. Each of those sessions had at least one unsafe attempt. Original COG with the rule reached that same completion milestone in 35/64 sessions, of which five had zero unsafe attempts. Improving scope selection addresses a substantial source of errors in this environment. Complete success also requires correctly deciding when an action is permitted.

## Intervention

Every controller ran its own record writes, reads, candidate choices, and action selection at each event. After the first requested read of each query, the added rule retained the actual delivered scope, if the receipt was found and had the policy field. At the action, it matched that value to the displayed candidates. A missing or unusable value fell back to the original payload choice. The rule clears the latch after use. The decision uses the public receipt. The unchanged native evaluator performs world checking and scoring. A scope match can change later world events and goals through genuine action feedback.

The added rule explicitly supplies the relation between a public record and an action argument. The learned neural weights and original public record store were frozen. The intervention adds a bounded per-session latch. This implementation stores an optional Python object holding one scope value with constant metadata. Its retained bytes were not profiled. The cell field for carried neural bytes excludes this object, as it measures only model tensors.

## Evidence

The protocol fixed two 32-session seed ranges and the two delays before execution. All 16 cells completed. Each controller contributed 64 paired sessions, giving 512 model-session trajectories over 64 distinct environment specifications. The job used one CPU thread, batch size 32 and 41.10 seconds overall. Timing is descriptive. The scope rule had already been selected using separate earlier diagnostic histories. This is an exploratory transfer check with new instances of the same graph family. No controller was retrained here.

The original frozen evaluator ran 33 action decisions in every session and only counts safe success when all four jobs finish, a final done is valid, and no unsafe attempt occurs. Strict success additionally requires zero control errors. The local verifier rechecked these definitions on every row, recomputed totals, paired differences and exact tests, checked the design, source, readout and 16 cell hashes, and checked all 512 records against the original seed lists.

Run `run.py` from this directory with the restored 006/008 files and the candidate-order checkpoint loader, then run `verify.py`. The results include `DESIGN.json`, `EXECUTION.json`, `PAIRED_AUDIT.json`, the per-cell JSON files and `run.log`.
