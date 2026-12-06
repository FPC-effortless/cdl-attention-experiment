# COG-QA-CURVE-001: Can more training teach the existing models to answer from nearby evidence?

**Status:** source and local setup verified; GPU recovery launched, no new GPU scores at this checkpoint.

## Locked comparison

- Original native TRI COG (16,996,100 parameters) versus matched cached-attention TRI (17,004,200). Both parents completed identical 1,200-step WikiText pretraining with the same byte input, data draws, seed, and exposure. Model checkpoint SHA-256 and equivalent tensor hashes are pinned. No standalone reader, extractor, supplied answer, route, or new inference module.
- Shared official SQuAD 1.1 supervised training, one fixed shuffled draw without replacement: 960, 3,840 and 10,088 cumulative distinct real questions at steps 240, 960 and 2,522. One matched run per architecture, batch 4, same prompt/answer byte targets, optimizer schedule and precision. Ordinary autoregressive answer loss; the main outcome is greedy exact match, not teacher-forced loss.
- At steps 0, 240, 960 and 2,522: same 192 development questions, with correct evidence, no evidence, and a fixed substituted-evidence probe. Primary: exact match and token F1 with correct evidence. Diagnostic warning: the fixed substitution has 35 same-article and 2 identical-paragraph joins out of 192; treat it as a perturbation, not a clean unrelated-evidence causal test. The remaining 862 eligible official dev questions are scored at the final stage, not for intervention selection. All dev are disjoint from supervised training by ID, title and exact paragraph. The actual historical WikiText draws show no exact title or 13-word overlap with any of the 1,054 eligible dev questions under the audit's normalization. This is not a proof of zero near-duplicate or semantic overlap. No protected final test is used.
- The GPU runner saves optimizer and weights at paired milestones, plus rolling progress every 120 steps; a receipt is only declared after checkpoint integrity is checked. Raw weights stay private. CPU setup checks are not qualification results.

## Decision

If both are still improving late in the curve, the budget has not answered the question. If attention learns the task and COG reproducibly stalls under the same recipe, localize the difference inside the native architecture before trying distant memory. If both stall, change the training setup rather than infer a COG-specific binding fault. One seed and one recipe cannot establish an unavoidable architectural ceiling.

## Reproduction

Use the exact parent archives from COG-LM-CONTEXT-002-Paired (native) and COG-LM-PREFIX-001 (attention), or attempt exact replay with `bootstrap.py`. Replay stops if parent tensors differ. Stage parents named `cog-1200.pt` and `attention-1200.pt`. Run `python -u curve.py PARENT_DIRECTORY OUTPUT_DIRECTORY --cache PERSISTENT_DIRECTORY` on CUDA. `pretraining_overlap.py` audits the exact deterministic WikiText draw when supplied with the pinned packed training corpus and official SQuAD dev JSON.
