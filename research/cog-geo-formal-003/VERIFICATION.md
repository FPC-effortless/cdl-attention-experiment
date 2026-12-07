# Verification report

Completed 7 December 2026. Source baseline: `934744655c3eac354ea89788773774e0cdba5fda`. No optimizer steps, language evaluations or GPU benchmarks were performed.

## Scope and evidence

| Evidence | Result | What it establishes |
|---|---|---|
| Lean 4.19.0 compilation | Passed | 24 theorem declarations, including helper and concrete-example results |
| Proof-source audit | Passed | No project axiom declarations, sorry, admit, unsafe or native_decide tokens outside comments; every theorem has an axiom report |
| Exact symbolic checks | 6 groups passed | Specified SymPy identities and exact finite examples |
| Numerical recurrence | 87 prefix states checked | Serial and ordered tree results agree at the tested inputs and tolerance |
| Chunked recurrence | 36 length/chunk combinations passed | Tested restart equivalence, including empty, singleton and odd lengths |
| Direct address and memory checks | Passed | Fixture route execution, one-record gather, empty read, payload isolation, global temporal rotation, overwrite and normalization |
| Binding controls | Passed | The stated A/B marginals collide, joint difference matches the formula, and zero-phase/projection-kernel controls lose information |
| Fixed block rotations | Passed | Tested noncommuting order, orthogonality, norm preservation and ordered associativity |

The numerical checks use float64/complex128 with explicit tolerance. They are algebra fixtures with precomputed coefficients and addresses, **not learned retrieval accuracy**. The exact symbolic checks establish their particular expressions; they are not Lean certificates. Logs and JSON receipts are under `evidence/`.

## What Lean actually checks

The affine theorem is parameterized by explicit coefficient monoid, offset monoid and distributive-action laws. A concrete natural-number instance is supplied. No real/complex instantiation, floating-point implementation refinement or complexity proof is included. The ordered binary-tree theorem proves equivalence to a flattened ordered fold for any supplied tree shape; it does not prove that the NumPy code constructs that tree correctly or that its runtime is parallel.

Direct-store results prove same-address readback, non-target preservation, last-write replacement, distinct-write commutation and preservation across any list of writes avoiding a query. These are generic store properties, not correctness of a learned router.

The collision certificate uses exact integer numerators with denominator 64 for the particular example: payload numerator $(12,12)$ and occupancy numerator 40. Every selected multiplication is exactly representable. The fixed-grid definitions use integer division for general inputs, so they are not a general rational-number implementation. Equality and different latest values imply the checked decoder impossibility for the represented payload/occupancy tuple; the temporal marginal's equality is established separately in the paper proof and exact symbolic check.

The capacity certificate is only the finite 3-histories-to-2-states case. The general $B\ge N\log_2K$ lower bound is a paper proof. Stability, routing margins, Vandermonde identifiability, Walsh complexity, Lipschitz bounds and finite-precision error bounds are also paper proofs, not fully formalized Lean results.

Lean's axiom reports list only standard foundations `propext` and `Quot.sound` where used; several theorems use none. No `sorryAx` appears. The file is trusted through Lean's kernel and its stated algebraic hypotheses, not because a text scan found no forbidden token.

## Review corrections incorporated

- Replaced the existing softmax slot reader in the proposal with a precisely defined indexed gather.
- Restricted scan coefficients to quantities available before the corresponding scan; nonlinear memory-aware gates do not inherit the same guarantee automatically.
- Distinguished payload isolation from continued rotation of temporal channels.
- Corrected the reference to use separate frequency and projection-rank dimensions and to rotate temporal state at all slots.
- Used an O(T)-combine ordered scan rather than a recursive O(T log T) verifier.
- Required identical future write coefficients in the soft-leakage difference theorem.
- Restricted finite-event reconstruction to stated phase-node and rank conditions.
- Distinguished paper proofs, generic Lean algebra, exact finite certificates and floating numerical checks.

## Remaining work

Formalize real/complex instances, analytical bounds and generalized finite-capacity arguments in a mathematics library; establish a refinement relation between the model implementation and specification; design and train a genuinely learned discrete router; then evaluate real-language binding and quality under calibrated exposure/compute/time budgets. GPU throughput, end-to-end memory and successful-session cost remain empirical measurements. The theoretical state formula alone cannot certify the user's deployment targets.

The separate joint research index could not be read with the active Pages connection. `INDEX_ENTRY.md` preserves the ready-to-append entry; this package makes no claim that the index itself changed.
