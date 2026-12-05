# COG-UNIT-003 GPU results

**Keep the shared, normalized scorer. Do not promote the eager dynamic fallback.** The clean-tag improvement came from changing the scoring geometry, not from fetching two messages. Tied rank 8 is the better next baseline if cues are imperfect, despite higher eager GPU cost than the untied scorer.

All nine paired fits completed on NVIDIA RTX PRO 6000 Blackwell Server Edition with torch 2.11.0+cu130. Seeds 107, 113, 127; 480 updates per fit. Same fixed tree and data across arms; the tied variants use fewer parameters, and tying and normalization are bundled in this comparison. The molab session was shut down and confirmed no longer running. Notebook (hosted copy in the private archive).

| Scorer and inference mode | Unseen exact tags | Exact tags near their distractor | Near distractor and softened cue |
|---|---:|---:|---:|
| Untied rank 5, dense | 2134/2304 | 1774/2304 | 427/2304 |
| Untied rank 5, top one | 2163/2304 | 1852/2304 (80.4%) | 514/2304 |
| Untied rank 5, validation-selected fallback | 2148/2304 | 1843/2304 (80.0%) | 525/2304 |
| Tied cosine rank 5, dense | 2304/2304 | 2304/2304 | 1781/2304 |
| Tied cosine rank 5, top one or selected policy | 2304/2304 | 2304/2304 | 1859/2304 (80.7%) |
| Tied cosine rank 8, dense | 2304/2304 | 2304/2304 | 2238/2304 |
| Tied cosine rank 8, top one or selected policy | 2304/2304 | 2304/2304 | 2261/2304 (98.1%) |
| Raw-code dot routing, same trained payload/readout | 2304/2304 | 2304/2304 | 2304/2304 for every arm |

Each count aggregates the same 768 families across three seeds, not 2,304 independent families. A family counts only if all five answers are correct. The third panel moves the cue 35% toward the competing tag. The raw dot-product control still uniquely selects correctly by construction and is a useful ceiling, not a learned result.

All three tied runs at each width selected the always-top-one endpoint on clean validation and therefore never fetched a second payload. Every tied clean run also reached the correct physical leaf on 3,840/3,840 views on each clean panel. On the stress panel, tied rank-five top-one exact leaf counts were 3,482, 3,301 and 3,369 of 3,840. Rank-eight counts were 3,821, 3,742 and 3,840. The confidence threshold was calibrated only on clean panels; this does not establish that a threshold calibrated on imperfect cues would fail.

For untied rank five, the selected fallback improved **true-path candidate inclusion** near collisions from 10,071/11,520 to 10,729/11,520 but reduced strict answers from 1,852 to 1,843. Fetching both peers can include the right message without making the model use it correctly. None of the three untied variants met the validation gate. Near-collision second-payload counts were 3,706, 0 and 1,891 out of 26,880 per seed.

## GPU timing

Medians across the three fitted checkpoints of each seed's synchronized median wall time, milliseconds. Each timing sample averages 16 calls. It measures the small eager graph, not per-request p95, chip energy or memory traffic.

| Variant | B1 dense / hard / compact | B64 dense / hard / compact | B256 dense / hard / compact |
|---|---:|---:|---:|
| Untied rank 5 | .536 / .513 / .776 | .640 / .598 / 1.048 | .653 / .617 / 1.085 |
| Tied cosine rank 5 | .707 / .678 / .981 | .810 / .771 / 1.102 | .833 / .799 / 1.138 |
| Tied cosine rank 8 | .698 / .678 / .976 | .814 / .771 / 1.088 | .830 / .792 / 1.119 |

The compact implementation was slower than dense on every observed seed/batch combination, even where the policy chose zero second messages. It still pays for the dynamic path's indexing, compaction, synchronization and scatter. A production implementation should directly use the simple top-one code path when fallback is disabled, not call the dynamic implementation with a never-fallback threshold. The harder model is faster than its *own* dense path, but the tied scorer is slower than the cheaper untied scorer on this device. Do not infer silicon area, energy, or accelerator speed.

Next: move the rank-eight control beyond identical bit tags to paired paraphrases or grounded aliases, with exact lookup and matched local dense controls. Compare raw full-space identity-preserving similarity, tied projected similarity and a learned address, using the same messages/readout. Profile the scoring cost first; do not commit a dynamic two-peer dispatch block on this experiment.

Raw notebook output SHA-256: `6a4949df6627e30e0ccb3ac1313b45ed616d972b5970539c56ccb804ecb8b7c9`. Embedded fallback source SHA-256: `22b4a43468a1c7bc64426bcade4b6499c146b99060c5e7680b8258ac2bd48f63`. This is a verified summary, not the raw JSON.
