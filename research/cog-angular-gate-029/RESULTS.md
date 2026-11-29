# COG-029 findings

On a fresh 48-world panel, the trained first-byte-weighted model achieved 191/288 correct seven-letter initial-edit reversals, up from 14/288 with COG-028 c11. All-16 accuracy improved from 3/144 to 14/144. Three seeds improved individually from 8, 5 and 1 to 59, 54 and 78 out of 96. Paired world bootstrap intervals for the absolute gains were 52.4–69.8 percentage points on reversals and 2.8–13.2 points on strict worlds, conditional on the three fitted seeds. The 48 numeric world identities and their owner names had zero overlap with the enumerated training histories. Held-out source pairs were generated separately. All text used the existing controlled ASCII grammar.

| Sealed source condition | Parent reversals | Wide-only continuation | Hard negatives alone | Selected model | Parent → selected all-16 |
|---|---:|---:|---:|---:|---:|
| Four letters, all positions differ | 141 | 206 | 203 | 211 | 14 → 10 |
| Seven letters, first differs | 14 | 14 | 78 | 191 | 3 → 14 |
| Seven letters, middle differs | 19 | 15 | 61 | 115 | 1 → 11 |
| Seven letters, last differs | 22 | 21 | 86 | 102 | 1 → 5 |
| Nine letters, first differs | 13 | 14 | 56 | 160 | 2 → 15 |

Each reversal column is out of 288. Strict counts are out of 144. The selected model combines mixed-length hard negatives, a sharpened and recentered gate initialization, a distractor cosine penalty and a fixed 2× weight on the first byte. Selection used development performance before confirmation. Training comprised 45 fits. Frozen tests add eight inference conditions across three seeds.

## Gain calibration and word geometry

The base accumulator sums equal-weight, position-rotated byte vectors, then normalizes. For two words with common suffix contribution c, their first-byte difference survives exactly in the unnormalized difference (c+a)−(c+b)=a−b. Normalization can put the words close together even then. For any nonzero u,v, one minus cosine equals (squared distance minus squared norm difference) divided by twice the product of norms. The large common component can reduce angular distance. Effect size depends on the actual embeddings.

In all 288 sealed first-edit comparisons the parent's true-boundary match ranked first. Mean accepted/rejected true-boundary cosine was 1.000/0.891. The signal available at the autonomous comparison boundary averaged 0.880/0.785 and pre-role gain at the digit averaged 0.804/0.749. For the selected model the respective figures were 1.000/0.628, 0.972/0.611 and 0.761/0.124. For seven-letter middle and last edits the selected model's rejected gains remained 0.390 and 0.384.

On the separate broad 36-world panel the parent scored 113/216 four-letter widely separated reversals but just 17 four-letter first edits. Seven-letter scores were 98 wide and 8 first edit. Source similarity already causes failure at four letters. In the frozen-model screen temperature alone produced the same aggregate reversal count as baseline across first, middle and last edits (13/216); moving the threshold alone gave 25, and moving both threshold and temperature gave 47. On the broad panel, sharpening and recentering raised first-edit reversals from 8 to 34/216. Adding prefix weighting raised that to 66. The adaptive reference gave 28, and prefix weighting alone gave 17.

## Causal interventions and residual

On the sealed initial-edit panel, replacing only the parent's two scalar calibration coefficients with the selected values gave 77/288. Restoring the parent's coefficients to the selected backbone gave 73/288. Combining the selected backbone and its coefficients gave 191. The backbone change includes fixed prefix reweighting and learned changes elsewhere. Reversals with a nearby instruction were 21 parent and 135 selected, compared with 14 and 191 for the distant instruction. Both positions use the same controlled template family.

| Seven-letter first edit | Parent reversals | Selected reversals | Selected all-16 |
|---|---:|---:|---:|
| Autonomous | 14 | 191 | 14 |
| Supplied load and comparison timing | 16 | 197 | 27 |
| Supplied effective gain at revised digit | 215 | 239 | 14 |
| Substituted owner read query as write address | 10 | 191 | 9 |
| Supplied gain and substituted address | 237 | 244 | 12 |

Of 144 selected-model worlds, 93 had all four revised-person answers correct. Only 28 had all 12 other-person answers correct, and 14 passed both. Thus, 79 worlds with correct revised-person behavior still lost at least one other answer. These observations leave the origin of those errors open, including errors present before revision. The address test probes one candidate address at one digit. Timing increased the number of strict successes and is worth carrying into the separate analysis of preserved facts. Four-letter wide strict accuracy fell from 14 to 10; the matched wide-only continuation achieved 28.

These results support an experimental conditional-write repair at the original parameter count. They cover three initialized models, controlled source words and one fixed family of English-like prompts. General factual QA, prose quality, serving costs and the 8.8M comparison require separate measurements.

## Matched ablations after 256 updates

On the 36-world panel, the calibrated hard-negative arm without the cosine penalty scored 80/92/83 reversals for seven-letter first/middle/final edits, each out of 216. Adding the penalty yielded 76/88/83, while all-16 counts improved from 6/8/2 to 12/12/9, each out of 108. Doubling the prefix weight on that arm gave 123/90/84 reversals and 9/7/5 strict worlds. The adaptive-reference arm produced 81/97/86 reversals and 8/7/5 strict worlds; combining prefix and adaptive changes gave 86/65/59 and 5/3/3. The training search favors prefix weighting for initial edits, with a trade-off on complete worlds. No single arm leads across measures.
