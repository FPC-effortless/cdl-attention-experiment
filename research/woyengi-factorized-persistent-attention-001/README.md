# FACPA-001

**Factorized Address-Content Persistent Attention** — Woyengi-derived research candidate.

Status: reference implementation and prospective protocol only. It is not trained, performance-qualified, independently reproduced, or globally novel.

## Core idea

Each layer has two retrieval routes into a bounded persistent value bank:

- a factorized entity × relation address distribution, inherited from the persistent-inference line of work;
- an independent content-similarity distribution for fallback retrieval.

A confidence gate mixes the two distributions for reading. Writes use only the address distribution and occur after the current token's read, so content fallback cannot redirect memory updates and the current token cannot read its own just-written value.

The layer also performs causal local softmax attention over the current token and at most W-1 prior tokens, with learned relative-distance bias.

## Source files

- [Reference operator](attention.py)
- [Engineering tests](test_attention.py)
- [Mathematical specification](MATHEMATICS.md)
- [Prior-art / novelty assessment](NOVELTY.md)
- [Experimental protocol](PROTOCOL.md)
- [Lean proof file](proofs/Basic.lean)
- [Pinned Lean project](lean-toolchain) and [Lake configuration](lakefile.lean)
- [Python and Lean CI workflow](../../.github/workflows/facpa-001.yml)

## What is proved versus tested

The paper note derives normalized read distributions, convex slot-update bounds, the exact no-write identity, and causal state construction. The Lean file contains a small intended formalization of convex-mixture normalization, interval preservation, and zero-write identity; it is not considered Lean-verified until the pinned CI build passes.

The Python tests target route normalization, causal-prefix invariance, one-shot/streaming equivalence, finite gradients, bounded cache shape, state round-trip and the W=1 edge case. Passing these tests would qualify only the reference operator, not language quality or GPU speed.

## Critical limitations

- Soft writes may blur distinct facts across slots.
- Factorized addressing may collide or fail to learn semantic factors.
- The content route can retrieve a useful value without establishing that its provenance is correct.
- The Python token loop is intentionally simple and not a fused or optimized kernel.
- Local attention plus compressed memory is not equivalent to unbounded full attention.
- The exact current COG length-attention and full-attention source revisions still need pinning before integration.

No existing COG source, checkpoint, training campaign, or evaluation boundary is changed by this proposal.
