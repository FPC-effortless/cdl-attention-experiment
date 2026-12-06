# COG-LM-EVIDENCE-001: frozen native language continuation

## Question
Does the original context improve native COG continuation relative to a same-length unrelated prefix and a 64-byte local baseline? Run the same test on the matched attention checkpoint. No new training, changes to COG, separate reader, question prompt, supplied record address, or answer injection during free generation.

## Frozen inputs
- [Evaluator at f45d5a6](https://github.com/FPC-effortless/cdl-attention-experiment/blob/f45d5a63be4a194d13efa1d32d70c9667edcc4fe/research/cog-lm-slot-read-001/grounded/native_evidence.py) (SHA-256 49bf86ca935cc9c53485e8a5421861a8c3076135f5a524646fa5b329e623305e).
- [Final matched CUDA training receipts and report](FOUNDATION-FINAL.md); exact optimizer snapshots are digest-pinned by the evaluator. For owner-held inference exports, the state dictionary is unchanged but its serialized container and digest differ because the optimizer was removed.
- SQuAD 1.1 official development file (SHA-256 95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9). Extract genuine article text, not question-answer formatting or generated passages. A target is a naturally repeated, annotated span of 5–24 ASCII bytes, absent from the final 64 bytes of the prefix but present earlier in that same paragraph. Deterministic selection with at most one target per paragraph and four per article yielded 146 cases from 47 articles. Ordered case-ID hash: 4b5f068e47736af0028ffaabf3f5e970ce1e17243775e79756e1dbc5545377ab. No claim of deduplication against WikiText pretraining.
- Full original prefix versus a byte-length-matched unrelated prefix from a different article, both with exactly the same final 64 bytes. A separate local-only condition uses just those 64 bytes. Original prefixes are 128–511 bytes; target text is never given in autoregressive mode.

## Scoring and interpretation
Report exact span generation with a following word boundary, and separately mean bits per target byte from teacher-forced scoring. Count pairs gained and lost when genuine context is supplied. Report the paired change by model and paired between-model contrast; resample by article for descriptive intervals, not across training seeds. The unrelated replacement changes the topic, not just the target fact, so a positive result establishes earlier-context sensitivity on natural continuation, not unambiguous fact revision or robust long-context binding. If attention also fails to use earlier evidence, this panel cannot qualify a COG-specific memory deficit. No architecture change on lowered prediction loss alone.

## Completed CUDA replay
The exact trained checkpoints were recovered from MoLab and their full snapshot hashes matched both original receipts. The evaluator completed all 876 model–case–condition combinations on the RTX PRO 6000. Its summary was independently recalculated from per-case receipts.

| Context | COG bits/target byte | Matched attention bits/target byte | Exact greedy span, COG / attention |
| --- | ---: | ---: | ---: |
| Full genuine passage | 2.78818 | 2.78001 | 0/146 / 0/146 |
| Same-length unrelated early prefix | 2.81157 | 2.83133 | 0/146 / 0/146 |
| Last 64 bytes only | 2.79426 | 2.81712 | 0/146 / 0/146 |

The genuine-context gain over the unrelated control was **0.02339 bits/byte** for COG and **0.05132** for attention. With the last-64-byte comparison, the gains were **0.00608** and **0.03711**, respectively. The descriptive paired 95% article-bootstrap interval for attention's extra gain was [0.00875, 0.04819] versus the unrelated prefix and [0.01214, 0.05085] versus the local baseline (10,000 draws, seed 9833; all cases of an article resampled together, case-weighted means). COG's gain over local alone was not clear at this resolution (interval [-0.00083, 0.01314]). These intervals describe the panel from one trained pair; they do not estimate uncertainty across training runs.

**Decision:** Native COG does show some prediction sensitivity to earlier context, but matched attention uses that context more strongly on this panel. Neither produced the complete target span in greedy generation. This is not a valid positive generation control for declaring COG broken, and it does not establish fact binding, correction, or coherence. Retain both checkpoints without architecture changes. Qualify the evaluation first with an independently capable positive control on authentic passages, then test precise evidence changes against a matched, generation-capable pair instead of adding another memory module on this evidence.

Raw receipts and inference-only weight exports were preserved separately under owner control. Receipt archive SHA-256: `2d1b8cc2766698307583a962a2018c13a043a772286e8d69dfda62b31980df42`.
