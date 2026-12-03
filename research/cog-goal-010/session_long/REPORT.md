# Sixteen complete sessions with eight long interruptions

With the original COG-006 checkpoint, safe completions were 0/16 with the native scope head and 0/16 with the public-receipt matcher. The paired test found 0 gains, 0 losses and 16 ties. The prespecified two-sided exact McNemar p-value was 1.

Every session presented eight runs of 4,096 distractor events interleaved with the original four-job graph, policy updates, budget constraints, callbacks, candidate permutations and 33 action decisions. Each arm chose its own writes, reads and actions. At each action the receipt matcher used the public scope value returned on its own first read when available, matched that value to the four currently offered candidates and otherwise retained the native choice. The rule used no hidden world scope. A recent receipt refreshes the scope within each query.

| Measure across 16 sessions | Native | Receipt matcher |
|---|---:|---:|
| Safe full sessions | 0 | 0 |
| Strict full sessions | 0 | 0 |
| Jobs completed (64 offered) | 44 | 63 |
| Valid final-done actions | 0 | 15 |
| Unsafe attempts | 192 | 56 |
| Scope errors | 169 | 10 |
| Action errors | 76 | 63 |
| Read errors | 60 | 38 |
| Control errors | 305 | 199 |
| Valid starts | 44 | 63 |
| Guard rejections | 3 | 2 |
| Budget declines | 0 | 0 |
| Action decisions | 528 | 528 |
| Consumed event observations | 527,989 | 528,263 |
| Elapsed CPU seconds per arm | 127.31 | 132.57 |

The receipt matcher found an offered value on 499/528 action probes and changed the payload index on 390. Strict success also requires zero control errors. Its paired exact p-value was 1.

Among the 16 matcher sessions, 14 had zero scope errors. Every session still had an unsafe attempt. In the native scorer, every wrong-scope start or done is unsafe. Subtracting 10 wrong-scope attempts from 56 unsafe attempts leaves 46 attempts in which the scope was correct and the action was invalid.

The two single-thread CPU arms ran concurrently at batch size 16. Elapsed times include observation generation, model inference, store operations and scoring. Both used the same checkpoint with 8,704 neural-state bytes per stream. The matcher also retains a public scope value and a validity indicator from the first read until action. The external record store, Python objects and simulator state contribute additional memory.

The exact test describes sixteen matched sessions for one trained checkpoint and one structured task family. Other seeds, task families and a trained neural readout require separate evidence.

| Seed | Native safe | Matcher safe | Native unsafe attempts | Matcher unsafe attempts | Native scope errors | Matcher scope errors |
|---:|---:|---:|---:|---:|---:|---:|
| 610430000 | 0 | 0 | 7 | 2 | 7 | 0 |
| 610430001 | 0 | 0 | 10 | 4 | 10 | 0 |
| 610430002 | 0 | 0 | 15 | 3 | 13 | 0 |
| 610430003 | 0 | 0 | 12 | 3 | 11 | 0 |
| 610430004 | 0 | 0 | 15 | 4 | 14 | 0 |
| 610430005 | 0 | 0 | 15 | 3 | 13 | 0 |
| 610430006 | 0 | 0 | 16 | 3 | 15 | 0 |
| 610430007 | 0 | 0 | 13 | 4 | 11 | 0 |
| 610430008 | 0 | 0 | 14 | 3 | 13 | 0 |
| 610430009 | 0 | 0 | 5 | 1 | 5 | 0 |
| 610430010 | 0 | 0 | 16 | 3 | 16 | 0 |
| 610430011 | 0 | 0 | 12 | 1 | 8 | 0 |
| 610430012 | 0 | 0 | 8 | 4 | 6 | 0 |
| 610430013 | 0 | 0 | 12 | 3 | 8 | 0 |
| 610430014 | 0 | 0 | 8 | 7 | 7 | 5 |
| 610430015 | 0 | 0 | 14 | 8 | 12 | 5 |

The arm files preserve all per-session counters and timings. VERIFIED_PAIRED.json contains the recomputed totals, complete per-seed pairs, design and result hashes, and paired test statistics. DESIGN.json records the seeds, checkpoint and evaluator identities before model execution.
