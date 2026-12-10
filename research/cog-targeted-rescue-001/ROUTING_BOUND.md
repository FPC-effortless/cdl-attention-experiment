# Scope of the local-address impossibility result

In the original U model, `Local.forward` forms each position's controller input from exactly five byte embeddings. Its address logits depend only on that input. The full core's recurrent vectors, background matrix and temporal side state do not feed this address head. The downstream wrapper adds contextual routing only for the `_ctx` arms.

Fix one trained seed and an annotated position type. Let s be a five-byte suffix and n(s,k) the number of positions requiring address k among observations with suffix s. Any deterministic suffix-only key predictor has at most

    sum_s max_k n(s,k)

correct predictions on those observations: it must select the same key for every occurrence of s. For a multi-seed comparison, compute this maximum separately within each seed, then sum. Pooling seeds under one common optimal mapping would be too restrictive because their trained weights differ.

The verified full panel contains 28,800 annotated writes and 4,608 final questions across the three seeds. Seed-specific optimal maps yield at most 4,741 correct write addresses (16.4618%) and 1,598 correct final-question addresses (34.6788%). Individual write ceilings range from 16.2292% to 16.8438%.

This is a finite-panel bound on required addresses at those positions. It is not a bound on full-model answer accuracy, all possible write schedules, background-memory computation, later COG implementations, or the contextual controller. U can still use its recurrent/background pathways. It also does not prove that `_ctx` learns identity: that is an empirical question.

`audit.py` regenerates and digest-verifies all 2,304 original matched counterfactual groups before computing these counts. Counterfactual sides and overlapping episodes are not independent statistical samples; the result is a deterministic interface check, not a population confidence interval.
