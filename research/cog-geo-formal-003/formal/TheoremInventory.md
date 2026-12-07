# Lean check inventory

Checked with Lean 4.19.0 (`6caaee842e94`, release), using only `import Lean`; no Mathlib. `Core.lean` contains no `sorry`, `admit`, or custom `axiom` declarations. The full compiler and `#print axioms` output is in `../evidence/lean-check.log`.

## Affine algebra and scan

`AffineOps` states the coefficient monoid laws, additive offset monoid laws, and a distributive monoid action explicitly. It does not assert a full semiring; those are more laws than this affine composition proof needs.

- `AffinePair.compose_assoc`, `compose_identity_left`, `compose_identity_right`: ordered affine pairs compose associatively and have the stated identity.
- `AffinePair.compose_apply`, `identity_apply`: composition of pair summaries agrees with nested state application.
- `AffinePair.foldPairs_apply`: the ordered summary fold applied to an initial state equals elementwise state evolution.
- `AffinePair.foldPairs_append`: concatenating chunks composes the later summary on the left of the earlier summary.
- `AffinePair.treeSummary_eq_foldPairs`: any ordered binary tree reduction gives the same summary as its flattened left-to-right sequence. This proves reduction correctness for any supplied tree shape; it does not prove that a particular implementation builds a balanced tree or its work/depth bound.
- `runList_append`, `runList_singleton`, `runList_two`: deterministic list evolution respects chunk append and the listed small cases.

## Concrete and finite examples

- `natAffineOps` and `nat_affine_composition_example`: a concrete natural-number affine instance, `(a,b)(s)=a*s+b`, with a checked composition calculation.
- `no_injective_three_histories_into_one_bit`: three distinct `Fin 3` histories cannot be injected into two Boolean codes. This is a concrete finite pigeonhole result, not a generalized theorem for arbitrary capacity or `B` bits.
- `scaled_AB_state_collision`: the two requested histories yield equal slot-plus-confidence state.
- `scaled_AB_slot_value`, `scaled_AB_confidence`: exact slot result `(3/16,3/16)` and confidence `5/8`.
- `scaled_latest_values_differ`, `decoder_cannot_recover_both_latest_values`: the later payloads differ, so a deterministic decoder of the equal state cannot return both latest payloads.

For the exact numeric collision, this formalization uses integer numerators on a fixed denominator-64 grid. The selected inputs, weights, intermediate states, and outputs are exactly representable on that grid, and `by decide` checks the concrete equalities without floating point or normalization assumptions.

## Direct-address writes

- `read_after_write_same`, `read_after_write_other`.
- `write_same_address_overwrites`, `write_distinct_commute`, `write_preserves_disjoint_reads`.
- `applyWrites_preserves_unwritten_query`: any finite sequence of writes whose addresses avoid a query preserves that query's value.

## Axiom report

The substantive affine and overwrite proofs report only Lean's built-in `propext` and, for function extensionality proofs, `Quot.sound`. The list-evolution results use no axioms. The concrete scaled-integer collision and decoder impossibility use no axioms. No project-defined axioms were added. These checks concern exact algebraic propositions only; they do not formalize floating-point behavior, numerical stability, hardware costs, or parallel runtime complexity.
