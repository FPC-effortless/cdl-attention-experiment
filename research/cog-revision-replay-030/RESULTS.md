# COG-030 paired revision replay

Three frozen COG-029 prefix checkpoints replayed all 48 seven-letter first-edit test worlds, both source orientations, both instruction settings and four queries. Unrestricted argmax reproduced all 2,304 original answer-correctness flags and all 2,304 joint timing-oracle flags. The diagnostic conditions reuse the same cases and fitted seeds. There was no new training. The selected 79 seed–world instances are the subset where the revised owner succeeded on all four queries while at least one other answer failed. Counts from this subset explain known errors and do not estimate population prevalence.

Every prompt introduces two owners, revises one, then introduces two more. Each probe appends the unchanged original question immediately after the specified complete clause. Gain suppression affects only the first layer's associative-matrix pathway over the specified bytes. Other state and token processing proceed normally. The omission control removes the complete revision clause. Answers about an owner before first introduction are excluded from the diagnosis.

| Trajectory of an incorrect final answer about another person | Answers | Seed–world instances affected |
|---|---:|---:|
| Earlier owner wrong both before and after revision | 27 | 9 |
| Earlier owner correct before revision, wrong immediately after, recovered by suppressing revision-clause matrix writes | 23 | 14 |
| Same transition, still wrong with suppression | 2 | 2 |
| Earlier owner correct after revision but wrong after later facts | 42 | 18 |
| Later owner already wrong immediately after own fact | 252 | 66 |
| Later owner correct immediately after own fact but wrong by end | 25 | 11 |

The 371 errors partition exactly at the answer level. A world can appear in multiple rows. Of 42 earlier-owner post-revision losses, 41 recovered at the final query when the two later clauses' first-layer matrix writes were suppressed. All 25 losses of the third owner's fact recovered when only the fourth clause's matrix writes were suppressed. Two errors remaining under the revision-clause suppression have alternative explanations involving other state pathways.

## Causes of initially unreadable late facts

Use the same prefix and query, change only the effective first-layer gain and/or write address at the queried person's original fact digit, and evaluate immediately. The diagnostic address uses the actual final query vector; it is available only to the experimenter. Of 252 selected errors already present at first availability, gain one recovered 236, the substituted owner address alone recovered 115, and both recovered all 252. Across the entire panel the corresponding immediate late-owner counts were 821 baseline, 1,122 gain-only, 987 address-only and 1,152 both, out of 1,152. Suppressing new comparator samples starting at the first later Log clause recovered 150/252 and yielded 1,024/1,152, introducing one new error. This identifies a harmful comparison pathway for some ordinary facts. It does not attribute every underwrite to an individual delimiter or infer permanent loss from an unsuccessful query.

## Acquisition versus retention

Setting both later digit gains to one brought the last owner's final score from 393 to 556/576 at the cost of reducing target reversals from 191 to 108/288. With supplied owner addresses as well, the last owner reached 576/576 while target reversals fell to 72/288, and strict all-16 fell from 14 to 11/144. Zeroing both gains gave 222/288 target reversals but only 1/144 strict. Intermediate gain 0.5 gave 182/288 target reversals and 23/144 strict. Mean autonomous effective gain on those later digits was 0.395, with mean intended address overlap 0.669. These oracle interventions isolate the write pathway and demonstrate the price of stronger writes. They do not constitute autonomous repairs.

On the full panel, supplied load timing alone gave 14/144 strict, supplied comparator sampling alone gave 25/144, and both gave 27/144. Joint timing rescued 17 seed–worlds and broke four previously correct ones. COG-029 sealed reversal counts for first, middle and final seven-letter edits were 191, 115 and 102/288 respectively. This replay provides no basis for increasing parameter count or privileging the final byte. Results cover the controlled fact grammar and three fixed seeds.

## Reproduction

Use the COG-029 source tree and three selected checkpoints from its evidence package. Set the inherited PYTHONPATH as described in COG-029. Run replay.py, later.py and acquisition.py, then analyze.py, summarize_later.py and summarize_acquisition.py. The archive contains the raw predictions or correctness flags and summaries of each intervention. The same seed–world instances occur across conditions; they are paired observations.
