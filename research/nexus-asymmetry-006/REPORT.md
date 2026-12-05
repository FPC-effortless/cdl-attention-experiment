# NEXUS-ASYMMETRY-006: train with memory, deploy without it

**Did not pass the promotion gate.** Do not integrate this historical auxiliary objective into COG or W-SPU.

This study tests training, not a branch deletion on old weights. Each of three seeds shares initialization, real training windows, learning rule and next-byte objective across three arms. The primary head always reads only the recurrent backbone. The two auxiliary heads have identical active capacity and next-byte targets; the local arm uses only two current-token slots and the history arm adds causally decayed earlier slots. Auxiliary heads and operations are physically absent in all saved inference checkpoints. The 32-byte half-life and 0.3 weight were fixed before scoring. The same 614 authentic DWIE training documents feed all arms; 88 development documents were not used to select checkpoints. Full raw-text test documents reset recurrent state only at document boundaries. CLARK and technical panels are fixed, previously studied transfer sets, not sealed programme-wide.

| Evaluation | Main only | Local auxiliary | Historical auxiliary |
|---|---:|---:|---:|
| DWIE development (88) | 3.72590 | 3.80642 | 3.76873 |
| DWIE official test (100) | 3.69161 | 3.77253 | 3.73450 |
| CLARK-News (48) | 4.15416 | 4.21430 | 4.18068 |
| Technical documentation (5) | 4.74805 | 4.77871 | 4.74954 |

Bits per byte, lower is better. On the primary panel, history changed loss by a signed gain of -0.04289 BPB vs main-only and +0.03803 vs the local control (positive is better); it beat both on 0/3 seeds.
Document-clustered intervals (conditional on these seeds): versus main [-0.04394, -0.04185], versus local [+0.03738, +0.03867]. The locked promotion rule required at least +0.02 BPB versus both on official DWIE, winning against both on at least two seeds, and no secondary corpus regression beyond 0.02 BPB versus either control.

Nine from-scratch fits, 180 updates and 207,360 prediction presentations per fit; 1,866,240 total. 332,661 official test predictions per fitted model. Per-seed training-only median elapsed times: 2.53 s main-only, 3.82 s local auxiliary, 3.90 s historical auxiliary. Same data and steps, not equal training compute. Main had 38,944 active parameters and both auxiliaries had 55,004. All deployed models have 38,944 parameters and 192 carried FP32 bytes, with identical inference graph; no inference speed or energy benchmark is claimed. Maximum observed split-chunk logit difference 0. Sources, per-document scores and deployment checkpoints are preserved without corpus text.

The supplied frozen bypass study (archive SHA-256 0265f7810621c3c35d815f72cd5ed113674c04221554569dd341e42077bb749b) and the separate [frozen decay factorial](https://github.com/FPC-effortless/cdl-attention-experiment/blob/e944455c2ce4203c572b5a93218ac69ae68f19c1/research/nexus-adapt-005/REPORT.md) both called themselves ADAPT-005. Neither isolated training effects. The present result is about one small recurrent training recipe only; no COG-CORE, factual revision, chip or Transformer comparison. Next priority is the already staged [matched real-source COG before/after test](https://github.com/FPC-effortless/cdl-attention-experiment/blob/8260b2e64feef9bb0749fea6891f4b277af62ff2/research/cog-clark-intake-001/REPORT.md), not tuning these outcomes against known test sets.
