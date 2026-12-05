# BUILD-005: shared causal pretraining before document QA

Question: does giving both BUILD-004 architectures the same causal language training improve the working reader, and does it narrow the gap? Do not warm-start only COG. Start with seed 17; do not promote on one seed.

- Same 1.70M causal cores, frozen 4,096-piece tokenizer, same article passages, same order, same 2,400 updates at batch 16 and length 160 (6,144,000 next-token targets per arm). Only human-written Quoref TRAIN context passages, not questions or answer labels. One epoch is not implied: contexts are revisited. Drop duplicate TRAIN passages and any TRAIN passage sharing an exact normalized 32-word span with Quoref DEV. This overlap check does not establish absence of all semantic overlap.
- Attach the identical BUILD-004 reader head and fine-tune both cores from their own matching pretrain checkpoint with the same seed, original 2,400-update QA recipe and original sampled rows. Compare to frozen BUILD-004 scratch references. This adds a training stage; not an equal-total-compute comparison to scratch. Across arms, matched training examples and updates, not matched GPU seconds.
- Reuse the unchanged Quoref development scorer, with official EM/F1, independently chosen unrelated control, and one-span reader. Quoref DEV remains a reused development panel, not a new final test. Gating carried from BUILD-004: >=30% exact and >=20 percentage-point correct-vs-unrelated gap; do not advance architecture if floor parity or below 95% relative exact. Promotion also requires additional seeds and a fresh final test. Preserve raw results and checkpoint hashes privately; publish only code and aggregates.
- No new memory machinery or inference-time hints. Neither this reader nor BUILD-004 qualifies memory carry or free-form coherence. If it passes reading gates, separately qualify evidence-first, question-later from carried state without replay against GQA's KV cache: both must also be able to answer with direct evidence. The causal cores of BUILD-005 are available for later generation tests; a text prediction loss is not a coherence score.

Replay in the pinned toolchain, using the BUILD-004 tokenizer, Quoref archive and mismatch map:

    python pretrain.py quoref.zip tokenizer.json pretrained
    python reader.py train quoref.zip tokenizer.json results --matched-core-dir pretrained
    python score.py quoref.zip results/free-17.pt MISMATCH.json results/free-dev.jsonl
    python score.py quoref.zip results/gqa-17.pt MISMATCH.json results/gqa-dev.jsonl
