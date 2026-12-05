# COG-JEPA-001: real-document latent objective, matched GPU protocol

**Status: audited launch and evaluation package. No training fit or efficacy result is included in this report.**

The motivation is [I-JEPA latent prediction](https://arxiv.org/abs/2301.08243), not a claim that JEPA replaces COG. This uses the existing attention-free COG convolution/memory schedule, freshly initialized with **1,698,528 deployed core parameters**. The 4,096-token tokenizer is trained only on screened real DWIE training documents, not TinyStories. The slow target encoder is an exponential moving average of the same backbone, with no gradient. This is a JEPA-inspired text objective, not a reproduction of I-JEPA.

## Data isolation and engineering checks

- Verified 702 official [DWIE](https://github.com/klimzaporojets/DWIE) training-side source texts without opening the 100 test-side documents. Against 1,157 unique [CLARK-News](https://aclanthology.org/2025.findings-naacl.168/) articles, zero exact or threshold-near matches; 29 DWIE articles excluded for exact multiword subject phrases. Retained 591/82 train/dev documents, of which 567/79 are long enough for the fixed inputs.
- Screened [SQuAD 1.1](https://rajpurkar.github.io/SQuAD-explorer/) official training paragraphs for the QA-head stage: 442 exact multiword subject-phrase exclusions, no exact or threshold-near article matches. Prepared 3,072 training and 384 article-disjoint validation windows.
- Guards cover normalized exact content, at least eight identical eight-word spans with 40% containment, and contiguous multiword suspect subject phrases. They do not prove alias-level entity disjointness or detect paraphrased copies. CLARK articles are real; questions are Wikidata-derived.
- Swapped a withheld target while holding student inputs fixed: the main loss did not change, target-dependent losses did, all three student objectives had finite core gradients, the teacher had no gradient and the weights were unchanged. Zero optimizer steps. Hashed 1,518 eval snapshots including 492 changed pairs; generated no predictions.

## Locked comparison

Three paired seeds, starting weights, sampled offsets, optimizer, eager training graph and inference architecture fixed. Each fit runs 1,200 updates, 16 contexts per update, 160 tokens each, predicting a separate 32-token withheld future span. The main objective stays next-token prediction. Controls: main alone and main plus prediction of the withheld tokens' empirical distribution. JEPA uses the same span and instead predicts its normalized EMA representation. Both training-only branches execute in every arm; only the loss coefficients change. This matches exposures and eager graph, not measured FLOPs. GPU device, precision, timings, and final deployed core-only weights are recorded.

After all nine fits, freeze the cores and train identical QA heads using the filtered SQuAD windows. Answer from the same chronologically eligible top article and original overlap selector. No supplied gold passage, answer span or choices at CLARK inference. The tokenizer differs from the prior reader qualification, so the earlier absolute scores are not matched controls.

Gate fixed before scoring: latent must beat **both** controls by at least **5 percentage points** on complete before/after pairs in every seed, with a positive question-clustered interval and no stable-answer loss larger than **1 point** per seed. Score exact canonical answers and report stale outputs separately. A failed SQuAD readout or floor result remains diagnostic; a positive result still needs independent authentic evaluation and a measured deployment cost. No persistent writes or W-SPU changes.

[Replay](REPLAY.md)
