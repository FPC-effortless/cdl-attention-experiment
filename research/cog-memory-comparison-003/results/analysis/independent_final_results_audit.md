# Independent audit of COG memory comparison 003

Recomputed from the four stored arrays of 384 per-story losses. No raw reserved panel was read and no model was rerun.

| Arm | Loss (nats/target) | Perplexity | Parameters |
|---|---:|---:|---:|
| original | 2.4502341443 | 11.5910604 | 3,745,866 |
| independent | 2.4478311325 | 11.5632404 | 3,785,898 |
| pairs | 2.4478449490 | 11.5634001 | 3,792,298 |
| wider | 2.4498643556 | 11.5867749 | 3,792,306 |

All recomputed means and prespecified paired bootstrap intervals match the published JSON exactly. Bootstrap: 10,000 draws, seed 94103, paired story-window resampling.

| Contrast: pairs minus control | Mean delta | 95% percentile interval | Stories favoring pairs |
|---|---:|---|---:|
| pairs_minus_original | -0.002389195 | [-0.002909272, -0.001853711] | 269/384 |
| pairs_minus_independent | 0.000013817 | [-0.000043007, 0.000069961] | 191/384 |
| pairs_minus_wider | -0.002019407 | [-0.002554212, -0.001479292] | 252/384 |

Negative deltas favor pairs. Pairs improves perplexity by approximately 0.24% relative to original and 0.20% relative to wider. Independent reads slightly outperform pairs at the point estimate, with a paired interval spanning zero. Explicit pairwise comparisons have therefore not earned their extra cost in this trial.

Recommendation: retain the original as the efficiency reference; prioritize independent multiread for further targeted memory tests. Do not promote the pair model or claim relational-memory gains from this language-loss result. These one-seed, unadjusted story-bootstrap intervals do not establish seed robustness.


## GPU training measurements

All four completed8192 steps with matched source/data/config identities. Recorded checkpoint digests agree between receipts and final results; this audit did not independently hash model checkpoint files.

| Arm | Timed training seconds | Targets/s | CUDA allocated peak (MiB) | Training time versus original |
|---|---:|---:|---:|---:|
| original | 5232.98 | 6412.11 | 235.608 | +0.00% |
| independent | 6153.84 | 5452.60 | 241.839 | +17.60% |
| pairs | 6620.61 | 5068.17 | 247.390 | +26.52% |
| wider | 5254.13 | 6386.30 | 237.620 | +0.40% |

Pairs takes 7.59% longer than independent reads, without a measured quality advantage. These training-step timings exclude setup, evaluation and checkpointing. The reported CUDA metric is allocated peak during training, not process RSS, reserved memory or serving memory. GPU prefill/decode remain unmeasured.
