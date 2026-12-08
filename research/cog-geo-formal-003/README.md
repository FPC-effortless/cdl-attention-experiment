# COG GEO FORMAL 003

A mathematical specification for direct-address geometric memory without token-history or softmax slot attention. The package separates conditional proofs, proof-assistant checks, exact symbolic checks and finite numerical checks from unmeasured learning and hardware claims.

- [Specification](SPECIFICATION.md): complete state, transition, routing, dependency and cost contracts.
- [Theorems](THEOREMS.md): 28 numbered results and limitations with proofs or counterexamples.
- [Verification report](VERIFICATION.md): exact proof-checking scope and executed evidence.
- [Lean source](formal/Core.lean): kernel-checked algebra and direct-store results.
- [NumPy reference](reference/direct_memory.py): supplied-coefficient executable core, not a trained model.
- [Sources](SOURCES.md): pinned baseline and literature boundary.
- [Index entry](INDEX_ENTRY.md): self-contained entry for the joint research index.

The main architecture change is an indexed gather after a static learned-parameter decision tree. The key restrictions are input-derived scan coefficients, fixed finite memory, conditional route correctness and explicit accounting for temporal rotation work. Hard routing needs a separately validated learning procedure. A direct indexed read can still be called hard attention in broader terminology; the precise avoided operations are defined in the specification.

## Reproduce

Use Python 3.12 or compatible, NumPy 2.3.5, SymPy 1.14.0 and Lean 4.19.0.

```bash
python -m pip install -r research/cog-geo-formal-003/requirements.txt
lean research/cog-geo-formal-003/formal/Core.lean
python research/cog-geo-formal-003/reference/audit_proof_source.py
python research/cog-geo-formal-003/reference/check_exact.py
python research/cog-geo-formal-003/reference/check_reference.py
```

The dedicated GitHub Actions workflow installs the pinned Lean release and verifies its SHA-256. It checks the proof and algebra scripts. The NumPy implementation executes sequential Python loops implementing a parallelizable scan graph; no GPU acceleration or speed measurement is asserted.

## Research boundary

No language model was trained. Supplied routes in algebra fixtures establish conditional update behavior only and must never be reported as learned retrieval accuracy. No native COG checkpoint or earlier research source is modified. Mathematical correctness of a primitive is not evidence for Transformer-quality language, semantic generalization, a 5x throughput improvement or unlimited lossless memory.
