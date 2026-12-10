# Internal review of the shadow admission integration

Date: 10 December 2026. Reviewed parent-authored `admission.py`, `integration_fixtures.py` and `test_admission.py`, and their interfaces to selector, resource, numerical and vendored shadow components. This reviewer implemented the numerical helper; this is therefore an independent internal review of the parent's integration, **not independent authorship or external replication of the entire package**. Selector and resource component internals have separate scopes.

## Result

No unresolved material integration defect was identified after the corrections below. This finding concerns consistency and fail-closed behavior of supplied records. It does not establish genuine provenance, adequate model training, selector calibration, a trusted external timestamp, or readiness of the current real COG campaign.

## Findings and resolved corrections

1. **Saved readiness sidecar was not authenticated during adjudication.** The implementation recomputed readiness and checked the independently retained digest, but did not read the saved `readiness.json`. A probe changed its `launch_authorized` value to true; scoring still proceeded. The sealed decision itself remained protected, but a misleading saved review artifact was not detected. The parent added a digest check against the independently retained readiness digest and a regression test. The regression passes.
2. **The saved base receipt copy now agrees with the held integration receipt.** The parent also added explicit authentication of `receipt.json` against `audit.shadow_receipt`. A second regression detects a changed local copy. This supplements authentication of the stored integration receipt, implementation components and exact decision bytes.
3. **An original backend failure cannot be promoted by Python replay.** Before integration freeze, the parent requested a mandatory per-check `original_backend_passed` boolean. The numerical helper now requires both the original backend verdict and replayed numeric comparisons to pass. A direct integration probe confirmed that false backend status blocks sealing even when the supplied reference/candidate arrays are equal. This prevents a Python/device tolerance-boundary discrepancy from silently changing the original verdict.
4. **Native-only scope cannot qualify a cohort.** The parent requires `per_candidate_runtime_gate` scope and matching candidate identity for each candidate. The separately supported original-Native gate remains limited to `native`. Passing that narrower contract does not clear rotation, anisotropic COG, GQA or other candidates. The targeted integration test passes.

## Boundaries verified

- Selector descriptors, plan candidates and numerical contracts must cover the same cohort; unsupported structural inputs cause whole-cohort abstention, without dropping an inconvenient candidate.
- The selected order comes from the authenticated historical ridge reconstruction. A caller cannot provide an independent order through this integrated locking API.
- Review records bind the plan, exposure and seeds, descriptors, metric definitions and threshold rationale, required language/retrieval/revision/preservation roles, and numerical coverage of the intended training recipe.
- Every candidate requires at least three paired seeds. Resource reservations must match campaign identity, candidate/seed inventory, required language/memory exposure and explicit target units.
- Numerical source/data identities and candidate-specific scope are enforced. Intended training-recipe coverage is a separately bound review statement, rather than inferred from a numerical preflight recipe.
- Synthetic evidence blocks ordinary admission. Explicit fixture mode requires a visibly synthetic campaign name and only synthetic numerical/resource fixtures.
- Post-commitment changes to the reserved ledger, review bindings, implementation or stored receipts are rejected. Missing outcomes still produce incomplete capability assessment rather than a false pass.
- A successful mechanical check grants no launch, pruning, positive budget credit or realized-savings claim. External timestamp attestation remains false.

## Random control reference

The new exact random reference is computed only after endpoint adjudication. Its formulas were checked against exhaustive two-candidate subsets for cohort sizes three through eight and every positive qualifying count. The actual precommitted random shortlist remains the primary control; overlapping subsets are not independent experiments or confidence intervals.

Zero qualifying candidates and incomplete outcomes retain null safety quantities. If more than two candidates qualify, every size-two shortlist necessarily excludes at least one qualifier; that result describes the shortlist's capacity constraint, and must not be attributed solely to ridge. Excluding any qualified model and losing all qualified models remain distinct outcomes.

## Executed review checks

Eight initial targeted integration tests passed in 0.066 seconds, covering native-only scope, actual numerical failures, intended-recipe coverage, synthetic admission, out-of-domain abstention, changed reservations, missing endpoints and retained receipt consistency.

After the sidecar correction, five targeted tests passed in 0.034 seconds: both sidecar tampering regressions, exhaustive random-reference agreement, null no-qualifier behavior, and rejection of invalid counts. These are **13 distinct integration tests**, plus the standalone probes described above. The updated numerical component separately passed **36 unit tests** in 0.013 seconds. All positive inputs were synthetic; no model, tensor backend, GPU or training process was executed.

## Reviewed source identities

| File | SHA-256 |
| --- | --- |
| `admission.py` | `8678697d5d1575ff4300fc339e0458807be16b2387b60d8a401a3f58df26f4c5` |
| `integration_fixtures.py` | `f3fd7f6676e32d4224660c3fc08db2aeb2d0366f8dea1b90c8943645ff704da2` |
| `test_admission.py` | `1221b7257d2a4d78f2faac153f14838d72685bff7806cf1f6f7a5422ae84c286` |
| `numerical.py` | `3b08e0206f35b516d93c95a619997905b0475eec14afa5d03f97f3e3367d3ed4` |
| `test_numerical.py` | `545905ed69230a731fddfbd4251cf16703645007466771df8a57b8949e5bdd4f` |

Later source changes require checking the affected conclusions and these identities again. The complete expected numerical inventory, feature mapping, scientific adequacy, truthful resource declarations and independently retained commitment still require review outside this software contract. Current real campaign status remains unbound; this review does not alter historical failures or protected evaluation boundaries.
