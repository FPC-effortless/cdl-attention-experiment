# FACPA-001 experimental protocol

Status: prospective. No training fit, GPU run, or scientific qualification is claimed by this source package.

## Objective

Test whether factorized address-content persistent attention improves causal language prediction and controlled fact retrieval over competent attention and recurrent-memory baselines at matched resources.

## Required arms

1. Full causal SDPA Transformer.
2. GQA control.
3. Local-window attention with matched window.
4. Product Key Memory-style factorized retrieval.
5. Recurrent Memory Transformer-style segment memory.
6. Gated DeltaNet or DeltaNet reference.
7. KDA / Gated DeltaNet-2 where source and compute permit.
8. Titans-style memory-plus-attention reference.
9. FACPA address-only read/write.
10. FACPA content-only read with address-only writes.
11. FACPA dual-route read with address-only writes (full candidate).
12. FACPA dual-route read with read/write distributions tied (negative control).
13. FACPA dual-route read with random confidence gate.
14. COG Native, COG length-attention and COG full-attention controls, once their exact current source revisions are pinned.

## Staged gates

### Gate 0 — source and mathematics
- Pin exact parent checkpoints, source revisions, tokenizer, corpus, split manifests and dependency lock.
- Run the Lean proof under a pinned Lean/Mathlib version; store the toolchain and successful command output.
- Run tests in FP32 on CPU and at least one independent host.
- Add gradcheck or finite-difference checks for all differentiable paths.
- Verify no future-token influence by perturbing suffixes.
- Verify one-shot versus arbitrary chunk boundaries and fresh-process state restore.
- Audit all state tensors and count actual bytes, not just logical slots.

### Gate 1 — operator qualification
- Compare vectorized and sequential reference outputs/gradients.
- Check normalized distributions, finite logits, softmax under extreme scores, zero-write identity, update bounds and long-horizon state finiteness.
- Test batch size 1 and >1, odd/even sequence lengths, empty initial archive, saturated gates and mixed precision.
- No GPU speed claim until full kernel and complete-model profiling.

### Gate 2 — controlled mechanism study
- Use a synthetic entity-relation task only as a diagnostic, not the main claim.
- Vary number of entities, relations, values, distractors, collision pressure, revision frequency, delay, and unrelated writes independently.
- Evaluate held-out entity/relation combinations and counterfactual value changes.
- Include exact-store, random-address, tied-read/write, address-only and content-only controls.
- Report per-seed results and failure cases.

### Gate 3 — language modelling
- Use one frozen, licensed natural-language corpus and byte/tokenizer definition.
- Train all arms with the same model-size target, data order, context schedule, optimizer tuning budget, seeds, precision and hardware.
- Report equal-token, equal-FLOP and equal-wall-clock comparisons separately.
- Include at least three seeds for development and independent held-out test evaluation.
- Measure BPB/NLL, throughput, prefill/decode latency, peak memory, retained state bytes and energy if reliable telemetry exists.
- Use long contexts beyond the persistent bank's capacity and test long-range dependency tasks.

### Gate 4 — architecture integration
- Integrate as a layer into the exact latest COG source only after the user's current length-attention and full-attention source identities are pinned.
- Do not overwrite, convert, or retrain existing COG checkpoints in place.
- Preserve original COG, COG length-attention, COG full-attention, Transformer, GRU, GQA, DeltaNet/KDA controls.
- Compare insertion at every layer versus selected layers; count all extra parameters and state.

## Stop conditions

Stop and report a negative result if gradients are missing/nonfinite or streaming differs beyond frozen tolerance; the route gate collapses; the address route fails unseen relation recombination; content fallback fails to improve over address-only; write interference is worse than tied-write controls; matched baseline adequacy is not met; or the candidate only wins under unequal exposure or evaluation leakage.

## Reproducibility record

Archive source commit, exact checkpoint hashes, environment lock, data hashes, seed, commands, optimizer/scheduler, token and FLOP counts, hardware, raw per-seed metrics, checkpoint restore receipts, test logs, and independent reviewer report. Keep exploratory and confirmatory splits separate.
