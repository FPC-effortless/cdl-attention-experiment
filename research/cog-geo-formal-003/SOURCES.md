# Sources and provenance

## Inspected implementation

- [Pinned TRANSPORT source](https://github.com/FPC-effortless/cdl-attention-experiment/blob/934744655c3eac354ea89788773774e0cdba5fda/research/cog-geo-transport-001/model.py)
- [Pinned BIND source](https://github.com/FPC-effortless/cdl-attention-experiment/blob/934744655c3eac354ea89788773774e0cdba5fda/research/cog-geo-transport-001/binding.py)

Both were read through the GitHub connector and the branch was cloned at that commit. This package preserves the baselines; new mathematical and executable specifications live in a separate directory. It does not re-certify past GPU campaigns or claim the joint index was updated.

## Primary literature checked

- [Gated Slot Attention, arXiv 2409.07146v2](https://arxiv.org/abs/2409.07146v2). The primary abstract describes bounded recurrent slots with softmax-linked computation. It is relevant prior art and a comparator, not evidence for the direct-index candidate's quality.
- [Gated Delta Networks, arXiv 2412.06464v3](https://arxiv.org/abs/2412.06464v3). The primary abstract distinguishes adaptive forgetting from targeted delta updates and describes a parallel training algorithm. A slotwise convex overwrite is not the same update.
- [Retentive Network, arXiv 2307.08621v4](https://arxiv.org/abs/2307.08621v4). The primary abstract reports parallel, recurrent and chunkwise execution. Recurrence/parallel equivalence is therefore not claimed as novel here.
- Semidirect Fourier Delta Attention, arXiv 2607.11897, was named in the supplied history. Its primary page could not be retrieved in this session; secondary indexed text was not used as proof or as a basis for novelty conclusions.

All mathematical arguments in THEOREMS.md are stated directly with their assumptions. Standard affine composition, Vandermonde invertibility, orthogonal norm preservation and pigeonhole arguments are used as established mathematics, not claimed inventions.

## Evidence classes

1. Paper proofs: THEOREMS.md gives the exact propositions and arguments.
2. Lean proof checking: formal/Core.lean and evidence/lean-check.log cover only the named algebraic, store and finite example results. Explicit algebraic structure hypotheses are not hidden empirical assumptions. Standard Lean foundational axioms are listed in the log.
3. Exact symbolic checks: reference/check_exact.py verifies specified polynomial identities and finite examples with SymPy.
4. Floating numerical checks: reference/check_reference.py compares executable specifications at finite test inputs; it does not replace universal proof.
5. Learned quality and hardware efficiency: not measured in this package.

Three gpt-6-luna subagents produced scan, binding and architecture reviews; the coordinating agent checked and integrated their work, requested corrections, and owns the final claims. Model choice follows the request to use lower-cost subagents. No billing-cost measurement is asserted.
