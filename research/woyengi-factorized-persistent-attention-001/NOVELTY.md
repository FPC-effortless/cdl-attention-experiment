# Prior-art and novelty assessment

Assessment date: 2026-12-13. Preliminary technical comparison, not a patent search or exhaustive scholarly review.

## Candidate

Factorized Address-Content Persistent Attention (FACPA) combines:
1. local causal softmax attention over a bounded recent-token cache;
2. a learned factorized address distribution over entity x relation slots;
3. an independent content-similarity distribution over the same persistent slots;
4. a confidence-gated convex mixture for reads;
5. address-only, post-read, convex slot updates.

The proposed distinction is not attention plus memory in general. It is separation of the write-address distribution from the read distribution, with a factorized semantic address path and a content-retrieval fallback over a persistent layer-local value bank.

## Closest prior art

| Work | Overlap | Difference to test |
|---|---|---|
| Product Key Memory (2019) | Factorized/product-key addressing and sparse retrieval over a large value table. | FACPA uses a dense factorized probability outer product, a separate content distribution, confidence mixture, and online address-only value updates. Factorized addressing alone is not novel. |
| Recurrent Memory Transformer (2022) | Segment-level recurrent memory passed through Transformer attention. | FACPA uses learned slot distributions and post-read slot writes rather than memory tokens as recurrent sequence positions. |
| Memorizing Transformers (2022) | Query-key retrieval over a persistent/recent key-value store. | FACPA adds factorized address and content routes plus address/read-write decoupling; still shares associative retrieval. |
| Gated Linear Attention (2024), DeltaNet and Gated DeltaNet | Recurrent compressed state and learned retention. | FACPA retains explicit slot values and softmax retrieval over bounded slots; it is not a single matrix-valued linear-attention recurrence. |
| Titans (2025) | Long-term neural memory combined with local/full attention; persistent memory parameters. | FACPA's central hypothesis is dual-route slot retrieval with address-only writes, not gradient-descent memory learning by surprise. Broad attention-plus-memory composition is already established. |
| Kimi Linear / KDA (2025) | Hybrid recurrent attention with periodic full attention; fine-grained state decay. | FACPA does not use KDA's DPLR/delta recurrence or its 3:1 KDA/full-MLA stack. Hybrid local+memory is a known family. |
| Gated DeltaNet-2 (2026) | Explicitly decouples erase and write gates. | FACPA's read-address/content separation is a different axis; it does not claim novelty for separate write/erase gates. |

## Woyengi lineage

- PERSISTENT-INFERENCE-003 reports factorized entity/relation addressing, protected slot writes, layer-local persistent attention, and language-model pilots. It also records that hardening writes reduced language quality and the gated delta-rule control remained the strongest language predictor in that campaign.
- COG-021 reports a structured-task effect from distinct addresses; this supports testing address separation, not a general language claim.
- COG-022 separates factual loading from revision; FACPA's write path is explicitly separated from its read mixture.
- COG-TRANSFORMER-001 is a different GQA/native hybrid with bounded archive selection and full-attention arms. It is not the source of FACPA's factorized address/content mechanism, and its initial PR did not contain trained quality results.
- December COG-TRANSFORMER follow-up records failed or incomplete gates; preserve those negative results.

## Novelty verdict

No global uniqueness claim is justified. Each ingredient has clear prior-art neighbors, and attention combined with persistent memory is established. The potentially differentiating hypothesis is the exact combination of (i) factorized semantic-address distribution, (ii) separately learned content distribution, (iii) confidence-gated read mixing, and (iv) address-only writes after retrieval.

That combination is a candidate contribution, not a demonstrated first. It needs a more exhaustive search and direct ablation against Product Key Memory, Titans, RMT, Memorizing Transformer, DeltaNet/Gated DeltaNet, KDA, and Gated DeltaNet-2. Search-result absence is not proof of novelty.

## Falsifiers

Reject or simplify the candidate if:
- the content route contributes no gain over address-only or ordinary local attention;
- address-only writes do not reduce destructive cross-fact interference at equal state and training budget;
- the confidence gate collapses to one route or becomes uncalibrated under distribution shift;
- factorized addressing loses to learned dense keys or a competent Product Key Memory control;
- a matched Gated DeltaNet/KDA/Titans implementation gives better quality-cost trade-offs;
- end-to-end GPU cost is worse than the quality benefit justifies.
