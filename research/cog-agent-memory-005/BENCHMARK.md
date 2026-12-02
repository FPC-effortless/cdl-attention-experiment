# Executed Track-A memory-control benchmark

**This is an exact record-store and fixed-controller engineering benchmark. No trained COG model, learned router, GRU or attention model was evaluated. The 256/256 result below is not a COG agent capability score.**

Run with `python3 benchmark.py`. `results/BENCHMARK_MANIFEST.json` binds the final source hashes, seeds, observation lengths and scope. `BENCHMARK_RESULTS.json` contains aggregates; the four `*_sessions.json` files retain every session, count, final decision and failure witness. These are engineering development cases, not an untouched learned-agent confirmation panel.

## What the executable system does

`simulator.py` supplies canonical operation type, owner identity, version, authorization and completion-evidence flags. Its fixed controller retrieves records and chooses start, wait, skip, decline, clarify or done. The verifier maintains independent exact ground truth and simulated started-job effects. It does not pass its store or future event schedule to the controller.

An invalid start decision does not cause the correct start to be supplied afterward. A later completion callback is observed only if that job was actually started validly. This makes failures affect subsequent observations instead of teacher-forcing a successful trajectory. A valid start produces authoritative started-job and cumulative-spend receipts. The environment computes those receipts; learning to infer a budget or outcome from raw tool text is not tested here.

The first task is research-job coordination. Other labels select project execution, ticket resolution and evidence assembly dependency motifs. These are four small task DAG shapes using one canonical schema/controller, **not four independent real-world tool environments or demonstrations of domain understanding**.

Each session includes:

- Four obligations with prerequisite checks and delayed completion callbacks.
- A protected goal and cumulative resource budget.
- An initial budget one unit below the total needed, a genuine decline before the last job, then an authorized goal/budget revision that allows completion.
- A current fact followed by a newer correction, duplicate, stale arrival and same-version conflict.
- A same-kind protected-goal replacement attempt without supersession permission.
- An unverified completion attempt and duplicate verified callbacks.
- Two unknown-owner probes and two store serialization/restore handoffs.
- Eight fixed distractor owners repeatedly revised; other unrelated observations carry an oracle-supplied ignore operation.

Gold semantic operation/authority/evidence labels and a fixed public task registry are privileged inputs. Neither parsing nor deciding what is relevant is learned. Missing observations, wrong routing from natural language and open-ended tool choice remain later Track-B/C requirements.

## Length and occupancy are separated

The main panel contains four motifs × four lengths × sixteen seeds = **256 sessions per control**. Lengths are **512, 2,048, 8,192 and 32,768 structured observation events**, not language tokens. Together they contain 2,785,280 observations per control.

The number of live records is at most **19**, held fixed across history lengths: goal, current fact, cumulative spend, four tasks, four started-job markers and eight distractor records. One distractor update occurs every sixteen nonscript observations, while the supplied ignore operation leaves memory unchanged on other irrelevant observations. Correctness does not therefore establish learned relevance filtering or arbitrary high-occupancy retention.

The bounded store has 120 slots, two candidate hash buckets and two ways per bucket. A lookup examines at most four distinct candidate slots. It does not scan token history or all slots. A separate capacity panel increases the requested working set, rather than treating extra distraction delay as extra capacity.

## Final main-panel results

| Control | Correct task trajectories | Memory-contract successes | Joint strict successes |
|---|---:|---:|---:|
| Independent unlimited exact dictionary | 256/256 | 256/256 | 256/256 |
| Bounded indexed record store | 256/256 | 256/256 | 256/256 |
| Last-arrival overwrite fault control | 0/256 | 0/256 | 0/256 |
| 64-event expiry fault control | 0/256 | 0/256 | 0/256 |

These controls are deliberately simple engineering references. The exact dictionary is not a byte-matched competitor; the faulty controls are diagnostic failure cases rather than optimized conventional architectures.

The bounded store answered all **6,656 scored decisions** correctly, completed **1,024 obligations**, correctly declined **256 budget-exceeding starts**, rejected **256 protected-goal overwrite attempts**, and showed no stale-fact use, goal drift, false completion, duplicate starts, wrong bindings or unknown-owner false hits in this low-occupancy main panel. All 512 in-process store handoffs preserved snapshots. Each length band independently passed 64/64 sessions.

Task success requires the correct full decision trajectory and all four externally verified obligations completed. Memory-contract success additionally requires every observed canonical write—including disposable distractor writes—to match the independent semantic reference, correct unknown-owner results and snapshot equality. Joint strict success requires both. Benign rejected distractor writes can fail the memory contract without necessarily failing task completion; those metrics are kept separate. A rejected required record can cause task failure and is never omitted from denominators.

## State and restart accounting

The record component uses **8,712 logical bytes**: 120 fixed 72-byte rows plus 72 bytes of fixed counters. Its self-contained record-store snapshot is **8,768 bytes**, including the header. The serialized number is larger than 8,736 bytes; this must not be called an 8,736-byte serialized-budget match.

Those numbers do **not** represent the whole controller or agent. The supplied public registry contains eleven owner identities (goal, fact, spend, four task IDs and four started-marker IDs) outside the bank snapshot. Python object overhead, simulator/verifier state and current observation/workspace are also not included in the bank's logical bytes. The registry is a Track-A oracle input, not evidence that the bank learned or retained the task directory.

The 512 main-panel handoffs reconstruct the memory component in the same process. The world and supplied registry remain available. These are not whole-agent process restarts or crash-durability tests. `records_tests` separately includes a fresh-process component snapshot/continuation check; that result remains distinct from the main panel.

The exact dictionary has variable Python storage; its measured final JSON snapshots are at most 2,683 bytes in the finalized main panel, but that is not its resident memory and is not allocation-matched to the fixed bank. CPU timings in the JSON include event generation, reference simulation and verification. They are not neural serving, prefill/decode or GPU throughput measurements.

## Capacity weakness exposed by bounded probing

Sixteen independent owner sets were tried at each requested occupancy. Already admitted records and the protected first goal were then checked. The requested fraction is the number of attempted unique inserts divided by nominal slot count; it is not the final achieved occupancy.

| Requested records per trial | Total requested | Admitted | Safely rejected | Wrong binding / admitted-record loss |
|---|---:|---:|---:|---:|
| 30 / 120 slots (25%) | 480 | 477 | 3 | 0 |
| 60 / 120 slots (50%) | 960 | 939 | 21 | 0 |
| 108 / 120 slots (90%) | 1,728 | 1,511 | 217 | 0 |
| 144 / 120 slots (120%) | 2,304 | 1,747 | 557 | 0 |

Some inserts are rejected **before the table is full** because their bounded candidate locations are occupied. Refusal preserves existing records but reduces usable capacity; it cannot be called successful memory of the rejected input. The main 19-record task workload did not encounter this problem in the tested seeds. Wider probing, relocation or a bounded overflow area are possible alternatives requiring explicit access-cost and capacity measurements.

## Harness checks and audit corrections

Separate fault injections verify that the scorer detects stale updates, forgetting, fabricated completion and wrong binding. For the fixed harness check seed, the premature-completion fault produces six false completion assertions, while the wrong-binding fault produces twenty-six wrong decisions. A good exact store completes the same episode without error. The manifest freezes hashes after these checks.

During engineering review, the initial budget check was strengthened from a per-action limit to cumulative spend with an actual decline and authorized revision. Task success was separated from the stricter full memory contract. A protected-goal test was corrected to use the same record kind so refusal tests the protection rule rather than kind mismatch. Earlier development outputs are retained in `preliminary_results_v0/` and `preliminary_results_v1/`; only `results/` corresponds to the final frozen source and should be quoted.

## What follows

This establishes a working exact memory-control reference and reveals an early-collision capacity trade-off. It does not establish that COG remembers goals, learns stable addresses, interprets corrections or performs autonomous work. The next learned-interface evaluation must remove supplied operation/address/authority labels as appropriate, train on carried-state task episodes, preserve all additional state in the budget and compare whole-task outcomes against these controls. Existing COG independent-read and pair-comparison checkpoints cannot be ranked for this purpose from TinyStories loss.
