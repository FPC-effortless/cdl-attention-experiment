# COG-038 causal replay and byte-passage results

On seed 9533, the change from 107 to 106 absent outputs concealed a turnover. Of the original 107, 82 became correct, 3 changed to an incorrect mentioned value and 22 stayed absent. Omission created 84 other absent predictions. A fresh panel showed 67 original absent outputs becoming correct and 78 new absent predictions. The two panels each contain 1,536 queries.

| Intervention | Correct, original | Correct, fresh |
|---|---:|---:|
| Native | 1,407 | 1,421 |
| Suppress other value writes | 1,421 | 1,431 |
| Force target gain to one | 1,435 | 1,443 |
| Replace both target write keys with native question keys | 11 | 13 |
| Replace read magnitude only | 1,395 | 1,394 |
| Replace read direction only | 1,490 | 1,490 |
| Replace both delta matrices | 1,474 | 1,480 |
| Replace upper recurrent state | 1,501 | 1,495 |
| Replace both matrices and upper recurrent state | 1,536 | 1,535 |

Donors keep only the queried pair in its original prefix position. Replacing read direction recovers 91 and 74 of the original absent predictions. Mean target gains in originally absent cases are 0.992/0.875 in the two layers on the original panel and 0.991/0.874 on the fresh panel. Both matrix content and recurrent context contribute. The joint transplant is an oracle diagnostic. An enforced identity between write and read directions is particularly destructive.

Twelve training-only direction-supervision fits tested whether the intervention could be translated to an autonomous model. Across three checkpoints and 9,000 paired families, ordinary training got 7,700 correct. Weak supervision got 7,704, strong supervision got 7,595 and shuffled weak supervision got 7,715. The primary weak-control effect was +4, paired 95% world interval −18 to +26. Strong supervision hurt by 105 families. No direction objective earned promotion.

| COG-035 primary byte panel | Correct / 11,520 | Wrong other-current | Absent | Target reversals / 1,440 | Strict / 720 |
|---|---:|---:|---:|---:|---:|
| Frozen 8-dimensional parent | 8,560 | 2,093 | 329 | 600 | 97 |
| Fitted 8-dimensional control | 8,564 | 2,122 | 319 | 609 | 92 |
| Fitted 32-dimensional payload | 8,578 | 2,107 | 308 | 611 | 95 |

The matched width effect on wrong other-current answers was −15, with a 95% world interval of −38 to +7. On 32 repeat worlds it was −13 (−34 to +7). On Fresh C the frozen parent, fitted narrow and fitted wide checkpoints produced 142, 138 and 137 paired reversals respectively. The wide continuation did not establish a general byte-level repair. All intervals condition on the three trained seeds. Both diagnostics use full-vocabulary output and keep the original architecture at evaluation.
