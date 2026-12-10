# Independent internal review of the shadow contract

Date: 10 December 2026. Scope: `shadow.py`, `test_shadow.py`, and `fixtures.py`.

This is an internal implementation review of an offline commitment and adjudication harness. It is not external replication, a model experiment, confirmation of a fitted ridge model, scientific qualification of a training budget, or proof of an externally trusted timestamp. Only synthetic fixtures were executed.

## Adopted operating rule

Ridge may prioritize candidates. It cannot stop, cancel or reduce an arm's training allocation. The next eligible comparison operates in shadow mode: every declared candidate/seed requires its full endpoint; ridge and random choices are locked before candidate training; complete development outcomes subsequently adjudicate whether an unselected candidate met both language and memory requirements. Simulated savings receive zero budget credit. Successful shadow adjudication does not automatically authorize live pruning or establish actual savings.

## Findings and corrections

1. **Endpoint data identity was initially missing.** Source and recipe hashes alone did not bind an endpoint to the plan's data inventory. The parent added mandatory `data_manifest_sha256` agreement and regression coverage for changed and missing identities. The targeted tests pass.
2. **Negative bits-per-byte values were initially admitted.** General finiteness checks did not enforce this unit's nonnegative domain. The parent added checks for both gate thresholds and endpoint measurements. The targeted test passes.
3. **Two candidates with two selected offered no elimination opportunity.** A primary rejection assessment could otherwise appear safe trivially. The parent now requires at least three candidates for the fixed top-two protocol. The targeted test passes.
4. **Plan and provenance fields are explicitly allowlisted.** Candidate endpoint labels cannot be inserted into a plan field and silently accepted. This is consistent with the separation between pre-run commitments and later adjudication.

No unresolved material implementation defect was identified in the reviewed scope after those corrections. The scientific and provenance limitations below remain.

## Information and authority boundaries checked

- The locking API accepts the declared plan and a permutation of candidate IDs. It has no endpoint parameter. The provided ordering is copied into an immutable-on-creation decision file, along with the random control and complete endpoint inventory.
- Random selection uses the same declared candidate inventory and fixed shortlist size, without replacement. Its seed and actual selected IDs are committed.
- A fresh output directory and exclusive file creation prevent accidental overwriting of an earlier commitment. Adjudication authenticates exact decision bytes against the separately supplied expected receipt, then verifies the plan and implementation identities.
- Endpoint identities, split roles, explicit protection flags, declared chronology, required exposure, metric availability and numeric domains are checked before qualification is reported.
- Every declared seed must meet every language and memory gate for a configuration to count as jointly qualified.
- `excludes_any_qualified` is the primary harm indicator. Retaining one qualified candidate does not conceal exclusion of another; `lost_all_qualified` is separately reported.
- Missing, failed and underbudget endpoints make the primary assessment incomplete. If all endpoints are complete but no candidate qualifies, the competent-model elimination rates remain null rather than becoming misleading zero-error results.
- Neither a successful result nor a changed endpoint enables pruning, positive budget credit or a realized-savings claim.

## Executed independent checks

Nine targeted tests passed in **0.010 seconds**:

- Data-inventory drift or missing identity rejected.
- Negative bits-per-byte thresholds and values rejected.
- Nontrivial elimination opportunity required.
- Later metric changes cannot modify sealed choices.
- Retaining one qualified candidate does not hide another qualified exclusion.
- No qualifying candidate yields an uninformative result.
- Missing, failed or underbudget endpoint yields an incomplete result.
- An existing decision cannot be overwritten.
- Success never enables pruning or budget credit.

These tests were invoked explicitly through Python's `unittest`; they supplement the parent's complete suite. Initial exploratory synthetic probes demonstrated the negative-BPB and top-two-of-two cases before correction. All temporary commitments were created in temporary directories. No historical evidence was edited and no neural training was executed.

## Remaining limitations

The rank order is supplied by the caller. The harness does not recompute ridge predictions or prove that the provided order follows the declared coefficients, scaler, allowed feature inventory or calibration domain. Such upstream evidence must be independently verified and pinned before a real prospective campaign. The harness must not be described as having verified ridge fitting.

Hashes and internally consistent timestamps establish a declared identity chain. They do not prove that a commitment was independently retained before training or that declared upstream facts are true. The expected receipt requires an independent pre-outcome commitment mechanism; the output correctly retains `external_timestamp_attested: false`.

A nonempty adequate-training rationale and fulfilled exposure counters do not prove scientific adequacy. The campaign must independently justify its horizon, recipe, data exposure and language/memory gates. The synthetic thresholds and small fixture counters are not a real campaign prescription. An unbound real campaign remains unready.

Shadow completion buys complete outcome evidence. Since every arm finishes, it still does not measure avoided training cost. Any eventual cost-saving claim requires a distinct live comparison with complete accounting.

## Reviewed source digests

| File | SHA256 |
|---|---|
| `shadow.py` | `7c425022076fc2b5122967911c4c3887c24fac4b8ec169ee7aa9fc84a9dff3c6` |
| `test_shadow.py` | `3147072421a539ab8937eb624944ecdfa399bfb99162b5bcf49a33875dd867d8` |
| `fixtures.py` | `ff6f018bfd704de7918d380f6dc271aef22f40b92487aee4d380261c103e3873` |

Subsequent code changes require rechecking the affected review conclusions and digests.
