# NEXUS-ELASTIC-008: does history add anything to branch dropout?

**Gate failed; do not promote this dropout scaffold to COG or W-SPU.**

The original SCAFFOLD-006 did not give its current-byte branch the same training dropout as its associative branch. This study adds that comparison on verified real-text splits. It preserves the original equations, loss path, sequence-level 50% dropout, 32-byte half-life and optimizer; it does not rerun the original private transcript training. Every seed's three arms used identical initialization, byte windows and dropout draws. The plain arm ignores the draws. Same deployed architecture (embedding, GRU, linear prediction head only). The branch-free checkpoints cannot run the extra branch. This is a shared-head dropout study, distinct from the earlier [auxiliary-loss comparison](https://github.com/FPC-effortless/cdl-attention-experiment/blob/5b06f34c306ac3820ae1e063413ce165fccebeb5/research/nexus-asymmetry-006/REPORT.md).

| Corpus | Plain | Current-byte + dropout | History + dropout |
|---|---:|---:|---:|
| DWIE development | 3.79805 | 3.85039 | 3.78601 |
| DWIE official test | 3.76184 | 3.81575 | 3.75129 |
| CLARK-News | 4.23027 | 4.25887 | 4.19163 |
| Technical documentation | 4.80274 | 4.78200 | 4.74718 |

Bits per byte (lower is better). Using signed improvement, history gained +0.06447 BPB against matched local dropout and +0.01055 against plain training on the primary holdout, beating both on 2/3 seeds.
- History versus main: descriptive document bootstrap 95% interval [+0.00956, +0.01153], conditional on these seeds.
- History versus local: descriptive document bootstrap 95% interval [+0.06320, +0.06572], conditional on these seeds.

Nine completed CPU fits, 184,320 byte prediction presentations per fit; 1,658,880 total. Training used 614 original-text DWIE articles. The full 100-document official test had 332,661 targets per model. The 48 CLARK and five technical documents were fixed transfer panels, not unseen programme-wide. [DWIE custody and source](https://github.com/FPC-effortless/cdl-attention-experiment/tree/c86e14bc4577a4948f95c6e83bde934649cd6bfb/research/cog-dwie-001); [CLARK data](https://github.com/belindal/ERASE/tree/b93f898780b3cf40fedd4e9a00c51af9a27688bc/CLARK_news/full); technical source URLs pinned in the bundle.

Across seeds, 942, 957, 928 of 1,920 sequences per fitted dropout model had the branch disabled. Active parameters per training arm: 38,944 plain, 40,170 current, 40,758 history. These are not compute-matched; median optimizer-loop seconds: 2.29, 2.37, 2.88. All deployments contain 38,944 parameters, 192 raw carried-state bytes; no latency or chip result. Real-document batched-vs-serial maximum BPB difference 3.59e-07. Open-answer correction, retention and actual COG remain unmeasured here. No corpus text is redistributed.

Regardless of the generic dropped-branch idea, do not infer persistent memory or claim savings from this byte-prediction comparison. The next programme step remains the already pinned [real-source COG revision evaluation](https://github.com/FPC-effortless/cdl-attention-experiment/blob/8260b2e64feef9bb0749fea6891f4b277af62ff2/research/cog-clark-intake-001/REPORT.md).

