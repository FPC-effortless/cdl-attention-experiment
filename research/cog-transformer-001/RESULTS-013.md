# COG-TRANSFORMER-013 — separate residency from simultaneous retrieval capacity

## Completed evidence
Auxiliary-loss/staged-restore run 48928959355: 8/8 real-input engineering jobs passed. Every mode matched model tensors, optimizer state, RNG and exposure counters bitwise after same-host two-step segmented versus continuous execution. This does not establish cross-host parity or private artifact restoration.
Full external document ranker rerun 48928908005: exact supporting-document pair BM25 vs learned, archive-only 244/820 vs 423/820 (29.76% vs 51.59%); cross-boundary 180/607 vs 288/607; local-only 8/26 vs 18/26; out-of-horizon 1550/5399 vs 2663/5399. Full-document access, not bounded or neural COG.

Full-panel capacity audit 48930859782: at final prompt byte, exact block intervals for all annotated supporting sentences. On 820 archive-only cases, at least one full sentence per support doc simultaneously physically coverable under ideal block selection: k2 2, k4 112, k8 756, k16 820. All annotated sentences fully covered: 0,58,638,820 respectively. Cross-boundary one complete sentence per doc: 156,469,602,607 of 607. Out-of-horizon: 4,15,52,56 of 5399 (some alternative annotated sentence per doc remains). This is not an accuracy ceiling or proof of semantic necessity; sequential retrieval across queries/layers, partial sentences and recurrent/encoded context can bridge missing literal blocks. Original k=2 control remains frozen, do not silently substitute k=8.

## New actual experiments submitted
- Same-weight k=2/4/8/16 real-document CPU prefill/decode runtime sweep, 8K/32K, up to 3 real heldout docs per length, warmup and 3 timed repeats, one LM update initialization. Measures carried state and runtime; no neural quality claim. 48931073667.
- Bounded archive block ranker: full 84,242 real train cases, heldout 6,852, seeds 17/29/43, FIFO/BM25/learned, all four k budgets, only question and resident raw 64-byte blocks for ranking features (no full-document lookahead); annotated sentence block targets; score complete sentence per support doc and resident block recall. External ranker, not COG neural training or answer generation. 48931257684.
- Trainer exposes --topk 2/4/8/16 only for archive modes, checkpoint config and output retain topk. Proposed additional k8 paired learned/hard/FIFO arms ×3 seeds after runtime/qualification, not a replacement for original 24 fits.

## Existing language training updates
Seed29 8,003,584 targets, 977 updates: local 2.043897 BPB, fade assisted 2.047962; active seconds 5617.10 vs 9566.38 on distinct CPU runners, no matched hardware speed claim. Seed17/29/43 local 2.510002/2.533039/2.526505 and full hybrid 2.510945/2.532959/2.526066 at 2,007,040 bytes each. Native seed43 2.508209 vs seed17 2.514355; remaining seed29 not yet verified. BPB is supporting telemetry not capability qualification. No checkpoint retention from those immutable jobs.

## Blockers
Private runner admission failure remains unresolved (48928523459 and 48928618128). No verified private artifact roundtrip and no substantial supervised neural fits started. No credentials/runner settings connector found; plugin discovery found no relevant Kaggle/MoLab/HF execution connector. Public Actions remain working. Do not expose weights, store secrets in git or pretend artifact privacy from a protected public branch. User needs private runner restored or authenticated private checkpoint access on a supported compute host. No billing or visibility change made. 
