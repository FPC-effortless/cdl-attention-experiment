# Resource reservation and reconciliation contract

Date: 10 December 2026. This component is offline preparation. It neither starts training nor authorizes a launch.

## What is now implemented

`resources.py` validates a declared all-arm resource ledger and computes its cost without treating unknowns as free. The public functions are:

```python
from resources import assess_resources, structure003_template, synthetic_fixture

pending = structure003_template()
assessment = assess_resources(pending)

# For contract testing only:
fixture = synthetic_fixture([("native", 11), ("rotation", 11), ("anisotropic", 11)])
synthetic_result = assess_resources(fixture, [("native", 11), ("rotation", 11), ("anisotropic", 11)])
```

The optional `expected_inventory` accepts candidate/seed pairs or dictionaries containing exactly `config_id` and `seed`. It must match the resource obligations exactly. A missing arm or seed cannot quietly produce a smaller “complete” reservation. The caller should derive this inventory from the sealed prospective campaign plan.

For measured completeness, a third argument, `expected_attempt_inventory`, is required. It is a separately retained manifest of all allocation IDs and invoice-line IDs, including failed attempts, independently obtained from scheduler/billing custody. This is different from the planned candidate/seed inventory. Its exact schema is `schema: "cog-shadow-attempt-inventory-v1"`, `campaign_id`, `allocation_ids`, `invoice_line_ids`, and `source_sha256`. The digest authenticates the other four fields serialized as sorted-key compact JSON, unescaped Unicode, no non-finite values, UTF-8 and a trailing newline. The ledger's actual ID sets must match that manifest. The expected manifest must not be regenerated from a filtered or incomplete expenditure ledger.

The API verifies this separate-input binding and reports `attempt_inventory_independently_bound`; it does **not** prove that the supplied inventory originated independently. `attempt_inventory_origin_independently_verified` stays false, and the provenance of that expected manifest needs external audit. A hash supplied by the caller is not an authenticity oracle.

Explicit pending values return a list of blockers and a null total. Malformed values, negative or non-finite quantities, duplicated obligations, double-counted charges, overlapping cost coverage, inconsistent clocks and oversubscribed hardware raise `ValueError`. Derived results are checked as well: finite inputs that overflow a sum or product cannot produce an infinite “complete” bill or resource total. The unbound template itself is a supported input, not an executable training specification.

## The real comparison remains unbound

The closest registered campaign, [COG-STRUCTURE-003 issue #174](https://github.com/FPC-effortless/cdl-attention-experiment/issues/174), proposes Native all-H, rotation, anisotropic and a GQA baseline with at least three paired seeds. Its prior [launch audit](https://github.com/FPC-effortless/woyengi-research-evidence/blob/fda34c23f7d00ae4da3d76edc2c1ba1adad5776a/research/COG-STRUCTURE-003/TRAINING-LAUNCH-GATES.md) did not admit full training. The previous assessment preserved those sources in COG-SHADOW-002.

`resource_outputs/STRUCTURE003_UNBOUND_RESERVATION.json` therefore contains **twelve minimum planning slots**, not twelve booked fits. The three seed identities per architecture, exposure unit and quantity, memory-example exposure, hardware, device counts, clocks, retry limits, rate or invoice evidence, funding cap and adequacy rationale remain null. Larger seed counts or additional regimes require additional rows and costs. The placeholder IDs do not claim to be canonical model/source identities.

The template's currency is USD solely as an unpriced accounting unit. It contains no current hardware quote, GPU-hour prediction, target throughput, dollar estimate or conversion to naira. A campaign using another currency must use it consistently or perform a separately documented conversion before providing the ledger.

## Exclusive allocation accounting

Each GPU allocation has one identity, one physical pool, a device count, start/end offsets, a billed duration, an attempt index, and either one fit identity or shared scope. Pools declare their hardware and device capacity. An interval sweep rejects simultaneous allocations exceeding that capacity. Equal end/start boundaries are allowed. Offsets must use one common campaign clock; summing independent process stopwatches is not a valid substitute.

Every allocation partitions its elapsed time into eleven exclusive primary phases: preflight, bootstrap, compilation, warmup, training, evaluation, checkpoint, logging, restart, idle and teardown. Their durations must reconcile to the allocation interval. These are primary wall-clock categories: asynchronous CPU and GPU activities can overlap physically and must not be added twice as if they were disjoint wall time. A shared block cannot hide per-fit training, and a complete reserved fit must have positive training duration.

The allocation is charged **once**. For a prospective rate estimate:

`allocation charge = billed seconds × device count × price per device-hour / 3600`

Allocated device-seconds, billed device-seconds and training device-seconds remain separate outputs. Provider rounding may make billed duration larger than the physical allocation. A rate must actually use the declared per-device-hour unit; a whole-node quote cannot be multiplied by device count without conversion. To represent an actual invoice, choose the invoice method instead. The API rejects simultaneous rate and invoice charges and rejects phase-money fields added to an inclusive allocation bill.

Measured-cost completeness requires declared actual invoice amounts and line identities, plus agreement with the separately supplied attempt/invoice manifest. A rate calculation from observed runtime remains an estimate. Reusing one invoice line for a GPU allocation and another charge is rejected. Receipt contents and rate truth are not independently verified by this module.

## Retries and completion

Each fit declares a retry allowance and its rationale. A prospective reservation must fund one complete first attempt plus every declared retry. An explicit zero allowance requires a rationale; it is a bounded risk choice, not a promise that failures will not occur. Attempts have unique contiguous indexes. A later measured ledger retains every failed attempt and flags expenditure beyond the declared allowance. A `reserved` attempt is rejected in a measured ledger: an unstarted reservation is not evidence of actual execution.

Failed or restarted work contributes to cost and device-seconds. It is not automatically added to successful scientific exposure. The fit-level completed training targets and memory examples describe the final scientific trajectory; the validator compares them with the required exposure. A failed or underbudget fit cannot yield `completion_ready:true`, even when its bill is complete. An attempted fit with no final endpoint does not become free. Contiguous indexes alone cannot detect a deleted failure followed by renumbering: the separate expected allocation/invoice inventory addresses that omission risk.

## Non-allocation costs and resource quantities

Non-GPU charges explicitly cover CPU/control, selector development, selector fitting and inference, data preparation, storage, transfer and independent confirmation. Each category must be covered exactly once. One bundled bill may cover several categories; duplicate category coverage or invoice line reuse is rejected. GPU-node CPU costs already bundled into its allocation charge should not be billed again. Use an explicit not-applicable zero with an evidence statement for an already-included non-GPU category; never substitute a missing amount with zero.

CPU core-seconds, byte-seconds of storage, transfer bytes, training FLOPs and integrated energy are recorded independently from money. They may remain unknown; their gaps are returned. `resource_metrics_declared_complete` describes whether the quantities and resource inventory are supplied. In a measured ledger, estimated quantities produce `estimated_not_measured` gaps and cannot make `resource_metrics_complete` or `resource_measurements_complete` true. Measured completeness also needs the expected attempt/invoice inventory; a complete collection of numbers for an incomplete list of attempts is insufficient. Missing fit allocations, non-GPU categories, expected cohort members, required retry reservations or actual scientific exposure counts appear in `resource_inventory_gaps` and block resource completeness. An invoice amount alone does not manufacture those measurements. Instantaneous power is not integrated energy, and `6ND` is not a measured COG FLOP count.

The ledger's explicit scope is `specified_campaign_incremental`. Historical label acquisition and earlier selector research remain separate in COG-SELECTION-002's historical ledger; this module does not charge sunk acquisition again to a new reservation or silently amortize it away. A complete lifetime selector-cost claim must additionally account for that history and its remaining unknowns. The current work makes no such claim.

## Readiness and scientific adequacy are separate

`reservation_ready` means that the declared future campaign inventory, allocation phases, costs, retry coverage and funding cap are internally complete. `adequacy_declared_reviewed` separately records whether a rationale and evidence reference were supplied. Neither proves that a training horizon is scientifically adequate, that a funding commitment exists externally, that an invoice is authentic or that future execution will finish. `adequacy_independently_verified`, `receipt_contents_independently_verified` and `launch_authorized` remain false.

Without a matching expected attempt/invoice manifest, a measured ledger can expose `declared_costs_complete:true` and its `declared_total_cost`, but `costs_complete`, `completion_ready` and `attempt_inventory_independently_bound` remain false, and the qualified `total_cost` remains null. This preserves useful declared arithmetic while refusing to certify completeness from the submitted list alone. `complete_lifetime_accounting` is always false because the component covers one specified campaign rather than historical acquisition and the entire research programme.

The wider campaign admission process must independently establish the source/data/trainer identity, numerical qualification, training recipe, convergence/exposure rationale and paired language/memory gates. A ratio such as twenty tokens per parameter does not qualify COG training by itself. Target units explicitly distinguish UTF-8 byte targets from subword targets.

The measured ledger similarly separates full cost reconciliation from successful scientific completion. Missing outcomes cannot be repaired with complete invoices. All shadow results retain `budget_credit_fraction:0.0` and `realized_savings_fraction:null`.

## Executed validation

Forty-six unit tests cover the pending twelve-fit template; complete synthetic reservation; exact cohort matching; shared costs counted once; phase reconciliation; rate/invoice and phase double counting; hardware oversubscription; boundary handoffs; unknown rates, timing and hardware; invalid numbers and finite-input arithmetic overflow; retry reservation and failed-attempt accounting; rejection of reserved attempts in measured ledgers; missing and undertrained endpoints; actual invoice requirements; estimated versus measured phase/resource quantities; invoice reuse; non-GPU coverage; currency mismatch; insufficient funding; scientific adequacy separation; unchanged zero savings credit; prohibited outcome fields in a reservation; expected-manifest digest and ID-set binding; omission/renumbering of failed attempts; and missing resource inventory or exposure quantities.

Independent internal review identified four material problems in the first implementation: arithmetic overflow could preserve a completeness flag, reserved attempts could appear in measured ledgers, estimated auxiliary resource counts could appear measured, and a self-reported attempt list could omit failed costs. Follow-up review also found that resource-coverage flags needed explicit missing-allocation/category checks. These remain recorded as reviewed corrections; the final tests exercise the original failure cases directly.

The examples under `resource_outputs/` include the real unbound template and its blockers, plus clearly synthetic complete reservation, measured retry-accounting with and without an expected inventory, and incomplete-cost cases. The synthetic prices, counters, phases, resource quantities, expected inventory and “receipts” exercise arithmetic and validation only. They are not empirical COG measurements or recommended budgets. The synthetic measured ledger deliberately retains estimated FLOPs and energy, so its monetary reconciliation can be complete while its resource-measurement coverage remains incomplete.
