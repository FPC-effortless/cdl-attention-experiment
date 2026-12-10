# Internal implementation review

Date: 10 December 2026.

This is a separate agent's internal review of the offline implementation. It is not external replication, a new neural-model experiment, prospective validation, or an independent audit of provider invoices.

## Scope

Read-only review covered `cogselect/policies.py`, `cogselect/evidence.py`, `cogselect/continuation.py` and `cogselect/accounting.py`, plus the authenticated historical continuation validator and receipt. The reviewer did not modify these implementation files or any historical source. The reviewer added `tests/test_review.py` and this document; corrections described below were implemented by the coordinating agent.

The reviewed production route authenticates the pinned Walsh JSON and pinned historical validator before parsing/executing the checked buffers. The historical validator checks the dataset and recipe identities, complete five-arm/three-seed panel, validation coverage, budget crossings, source identities and explicit absence of protected TEST access. The new selector receives narrow prefix records. Adjudication and resource replay are separate from selection.

## Findings and corrections

### 1. Prospective monetary provenance needed a stricter contract — corrected

The initial `complete_bill` helper accepted a collection of `status="measured"` amounts with no receipt references or scope, and returned `is_measured_total=True`. The historical report still kept actual dollars and realized savings null, so this did not create a current measured-savings claim. It did create a path for a future caller to turn unsupported declarations into an apparently verified total.

The corrected helper requires a nonempty receipt reference and scope for measured entries, a reason and zero amount for a not-applicable entry, and explicit assumptions for a scenario entry. It returns `all_amounts_declared_measured_or_not_applicable` and keeps `receipt_contents_independently_verified=False`. A complete declared bill is therefore explicitly distinct from a separately verified invoice. Missing categories still leave the total null.

The new review tests check these requirements. Receipt contents, allocation boundaries and invoice authenticity still need independent verification in the prospective protocol; a string reference alone is not proof.

### 2. Replay exposure should follow actual replay records — corrected

The initial historical ledger derived replay target presentations from the fit observations. This happened to agree exactly with the pinned receipt, which contains 45 complete same-session replays of 1,148,007 targets each. The reusable calculation was changed to follow the actual replay inventory. This prevents an expected-but-absent replay from silently being counted as completed if the ledger is later reused. The pinned total remains 51,660,315 replay target presentations.

### 3. Overhead scenario denominator needed to be explicit — corrected

The cost-sensitivity scenario separates the full-training denominator from overhead shared by both strategies. With training fraction `f`, extra policy overhead `e`, and common overhead `h`, all expressed relative to the full-training baseline, the reduction relative to the complete baseline is `(1 - f - e) / (1 + h)`. This is an algebraic scenario, not measured runtime or invoice savings.

### 4. No endpoint leakage found in the reviewed selection code

All 14 continuation policies were checked across all three seeds after poisoning terminal BPB, terminal target counts and final timing fields. Every schedule remained unchanged. Removing the terminal observation entirely also left every schedule unchanged.

For both successive-halving schedules, poisoning a 30-second loss for an arm eliminated at 15 seconds left the schedule unchanged. Finalists remained a subset of the prior survivors. These checks operate on already loaded synthetic mutations and do not overwrite historical bytes or bypass the production input authentication.

Pre-run random selection was also exercised with candidate identities but no measurements. It does not need or pay for candidate prefixes. Every pair costs 120 nominal training seconds and starts two fits; the matched-prefix random comparator costs 165 nominal seconds and starts five fits. Their different cost bases are preserved.

### 5. Historical duration reconciliation and conditional accounting are consistent

The pinned complete panel reconciles as follows:

| Quantity | Seconds |
|---|---:|
| Training loops | 901.1407239170157 |
| Setup | 6.119003010999904 |
| Warmup | 4.571616343000642 |
| Evaluation | 60.626818633000084 |
| Checkpointing | 1.5893461789987668 |
| Logging | 13.72220201098321 |
| Unclassified local residual | 8.772003232001452 |
| Local-fit wall sum | 996.5417133259998 |

Training plus the phase components plus the residual equals the local-fit wall sum, with zero reconciliation error in the reviewed execution. The ledger does not add both the wall total and its components. Bootstrap and same-session replay durations are separate. Their sum with local-fit durations is not identified as provider-billed time or overall elapsed makespan.

The stopped-fit overhead interval is explicitly conditional on preserving the archived trajectory, evaluation schedule, setup and warmup, without extra stopping/resumption cost. It is not a bound on future complete cost. Additional selector, scheduling, persistence, restart and confirmation costs remain unknown; realized savings and the upper bound on future complete cost remain null.

## Learning-curve and interpretation limits

The extrapolators use only the two trained prefix observations and fixed functional shapes. They reject fewer than two points and do not report fitted shape uncertainty or confidence bounds. Two points cannot identify a flexible three-parameter learning curve. Endpoint errors are calculated after the choices and are not used to select a fitted shape.

The inverse-time forecast has the smallest retrospective endpoint error in this particular panel. Selecting that form because of this observation would be additional development on the same evidence, not prospective confirmation. All three fixed forms retain the same endpoint language winner here, so better forecast error does not demonstrate better selection value or cost savings.

The new continuation ranker uses alphabetic arm identities to break exact score ties, whereas the historical continuation implementation used its fixed arm order. The archived observations have no ties that change the reported schedules. This is a documented new-policy detail, not a claim of recovering the original implementation byte for byte.

The Walsh panel has no trained cognitive endpoints, and its 60-second horizon is not evidence of adequate pretraining. Retaining a structural lineage is an exploration safeguard; it does not prove that lineage has acquired memory competence. No policy in this package is scientifically qualified for 100M–2B selection on the basis of these records.

## Executed review checks

Command:

```bash
python -m unittest discover -s tests -p test_review.py -v
```

The test module covers terminal-label and terminal-cost poisoning; removal of endpoint observations; halving's exclusion of later eliminated-arm measurements; random selection before measurements; random resource accounting; historical phase reconciliation; required monetary provenance; explicit scenario/not-applicable justification; declared versus independently verified totals; and incomplete-bill rejection.

Reviewer execution: **10 tests passed, no failures, 0.019 seconds**. A separate direct check confirmed distinct losses in all six archived prefix panels, so the tie-order change does not affect these historical choices.

The coordinating runner records the final test outcome and reproduction hashes with the delivered evidence. These implementation checks support the correctness of offline simulation and boundary enforcement. They do not establish prospective savings, training convergence, statistically independent generalization, or model capability.
