# COG-JEPA-001: locked before/after QA test

**Gate: NOT PASSED**. This probes transfer from training objective to open-answer reading on real news. It is not persistent memory revision.

Nine previously verified frozen COG backbones were scored with a matched extractive reader training protocol. Each reader saw the same screened SQuAD groups and the same time-eligible top CLARK-News article selection. Annotated answer spans and choices were not supplied to the model during CLARK evaluation. The authentic published articles use Wikidata-derived benchmark questions, not independently authored ones.

| Training objective | Seed | Both sides correct | Before correct | After correct | Stable exact | Stale answer |
|---|---:|---:|---:|---:|---:|---:|
| main | 17 | 0/492 | 3/492 | 2/492 | 2/529 | 1/492 |
| main | 29 | 0/492 | 2/492 | 1/492 | 0/529 | 3/492 |
| main | 43 | 0/492 | 2/492 | 1/492 | 3/529 | 1/492 |
| future_tokens | 17 | 1/492 | 2/492 | 1/492 | 0/529 | 0/492 |
| future_tokens | 29 | 0/492 | 1/492 | 1/492 | 0/529 | 1/492 |
| future_tokens | 43 | 0/492 | 1/492 | 1/492 | 0/529 | 1/492 |
| future_latent | 17 | 0/492 | 4/492 | 1/492 | 1/529 | 2/492 |
| future_latent | 29 | 0/492 | 3/492 | 4/492 | 2/529 | 2/492 |
| future_latent | 43 | 0/492 | 1/492 | 2/492 | 3/529 | 1/492 |

The locked bar required latent training to beat both controls by 5 percentage points per seed on complete pairs, with a positive paired question-cluster interval and no stable-answer accuracy decline larger than a point. A floor in the readout limits the ability to draw conclusions about the underlying representational competence. No deployment speed or persistent write was qualified. CLARK input and fit budget were unchanged after the check was defined.

SHA-256 of original GPU evidence archive: 6225621acf6551cb5c477862cf67b879ef4249173ea9ba784c0a3fa8a3f1fde8

[Locked setup and replay](https://github.com/FPC-effortless/cdl-attention-experiment/blob/901d0f4129e9753b1158818bc7076e6c5b4832d8/research/cog-jepa-001/REPORT.md)
