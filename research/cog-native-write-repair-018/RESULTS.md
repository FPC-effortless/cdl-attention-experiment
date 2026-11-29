# Native factual interference, round 018

Fifty-one completed training fits comprise 24 at 32 updates, 15 at 128, and 12 at 256. They are paired continuations of three pretrained seeds. Four of the 256-update runs are duplicate controls because two seeds already exceed the gate-reopening threshold. An additional 18 development evaluations tested six fractions of the ordinary weight update in each seed. None of the interventions increases trainable parameter count or carried state. The partial-update and balanced-question checkpoint sets both run the exact parent inference program.

| Strict episodes, pooled over three seeds | Parent | 128 ordinary updates | Quarter update | 256 varied words and balanced queries | Same 256, plus address loss |
|---|---:|---:|---:|---:|---:|
| Clean original people | 372 | 247 | 367 | 206 | 91 |
| Original people after two later records | 94 | 127 | 115 | 87 | 70 |
| The two later people | 196 | 162 | 197 | 256 | 198 |
| Unseen names | 0 | 1 | 3 | 35 | 21 |
| Unseen source pair | 4 | 2 | 2 | 0 | 0 |
| All eight answers, familiar spellings, distinct later values | 20 | 20 | 23 | 50 | unmeasured |
| All eight answers, fresh name roster, familiar sources | 0 | 0 | 0 | 0 | unmeasured |

Every measured cell is out of 960. The all-eight rows use a separate rendering and require every person under both sources. The quarter update improved the loaded primary count by seed by 0, 17, and 4. It changed clean counts by 0, -6, and +1. The balanced 256-update recipe increased the all-person count but lost 166 clean successes. The 32-window matched language probe improved from 4.346 to 4.297 BPB for the quarter step and to 4.157 for the balanced recipe. These absolute BPB scores are specific to this corpus slice and these checkpoints.

The earlier frozen-model intervention identified destructive cross-person writes at the two extra value digits. For the native delta write B' = B + g k (v - k^T B)^T, the effect on a fixed read q is proportional to g (q^T k). It also depends on the innovation vector. The alignment loss used identity and record spans at training time and modified the actual learned addresses. The held address objective improved across all seeds, from 2.16/4.55/3.03 to 0.71/2.10/1.70 in the matched 256-step arms. Yet loaded original-person recall fell by 17 and later-person recall by 58. The proxy objective alone is insufficient to organize useful writes and reads.

The weak seed's background digit roles were active on all 16 name/value probes. Opening the write bias raised its mean sigmoid-squared gate from 0.00123 to 0.76361 and the local gate slope from 0.00237 to 0.18912. Zero clean and loaded strict successes remained after reopening and after the 256-update matched fits. Preserving more local context was also insufficient. A 0.15 floor on the context contribution yielded 66 clean and 43 loaded versus 97 and 62 under the matched ordinary context path. Full context bypass of that attenuation yielded zero on both. This is evidence against either one-factor repair. It does not exclude seed-dependent coadaptation, capacity limits at larger loads, or different training regimes.

No attention, external store, fact lookup or semantic role tags were supplied at inference. The experiment establishes small improvements on a four-person synthetic task. It provides no direct test of encyclopedic recall, new initializations, long sequences, or model scaling.
