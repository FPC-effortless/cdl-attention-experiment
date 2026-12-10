# Independent internal review: resource accounting

Date: 10 December 2026. Reviewed scope: `resources.py` and `test_resources.py`.

This was a read-only implementation review by a separate agent. The implementing agent made the corrections; the reviewer wrote only this report. All executed inputs were synthetic accounting fixtures. No model training, GPU work, price lookup, invoice retrieval or protected evaluation occurred.

## Findings reproduced and corrected

### 1. Finite inputs could produce an infinite complete total

Setting each synthetic measured invoice amount to `1e308` caused the original implementation to return `costs_complete:true`, `completion_ready:true` and `total_cost:Infinity` with no blockers. Summing finite CPU-resource quantities similarly yielded an infinite total marked complete.

The implementation now rejects nonfinite or negative derived numeric output, including sum/product overflow. Input integers too large for the numeric checks also fail admission. Targeted tests cover invoice accumulation, physical-resource accumulation and rate-derived products.

### 2. An unstarted reservation could count as measured execution

Changing the first attempt's status to `reserved` in an otherwise measured fixture still produced a complete measured comparison. The measured ledger now rejects reserved attempt statuses. Reservation planning and actual attempt accounting remain distinct.

### 3. Estimated physical quantities could appear measured

Estimated FLOPs, energy and non-GPU resource quantities previously left `resource_metrics_complete:true` in a measured ledger. The output now separates declared numerical coverage from measured coverage and reports `estimated_not_measured` gaps. Complete bills do not imply measured FLOPs or energy.

### 4. Missing failed attempts could disappear without a coverage reference

Deleting all failed first attempts and renumbering the successful retries changed the synthetic bill from 2.7 to 2.4 while the original code still reported complete measured costs. A final fit inventory alone cannot prove acquisition-cost completeness.

Measured completeness now requires a separately supplied expected allocation/invoice inventory. If it is missing, the result retains declared totals while withholding measured-completeness claims. If failed allocations are deleted but the separately retained original inventory remains fixed, the result reports an inventory mismatch and `total_cost:null`; the remaining declared subtotal stays visible. Canonical inventory identity is verified, but the inventory's independent origin is explicitly not attested by this local module.

### 5. Missing resource categories could still appear physically complete

After the first corrections, deleting all fit allocations or removing a non-GPU category correctly blocked cost completeness but still left physical-resource measurements marked complete. Resource coverage now also requires the allocation inventory, non-GPU categories, expected cohort, planned retry coverage and measured exposure counters. The corrected empty-allocation and missing-category probes both return `resource_measurements_complete:false`.

## Targeted verification

The reviewer independently ran **17 selected tests; all passed in 0.010 seconds**. The selected coverage included:

- Finite-input monetary, resource and rate-product overflow.
- Reserved attempts in measured ledgers.
- Estimated versus measured resource coverage.
- Missing expected attempt/invoice inventory.
- Deleted failed attempts compared with a separately retained inventory.
- Complete measured coverage when all synthetic requirements are supplied.
- Missing allocations, categories, cohort entries and exposure counters.
- Paid failed attempts without double-counting them as final training exposure.
- Oversubscribed hardware, duplicate invoice lines and mixed currencies.
- Zero budget credit and absent realized-savings claims after successful accounting.

The review also inspected rate-versus-invoice exclusivity, inclusive allocation bills versus exclusive phase timing, shared setup accounting, explicit unknown quantities and retry reservation. No unresolved material defect was identified in this reviewed scope after the corrections.

## Boundaries that remain

This module validates a declared, specified campaign's incremental ledger. It does not authenticate the contents or completeness of external invoices, prove the origin of the separately supplied inventory, reconstruct lifetime research costs, validate scientific adequacy or authorize a launch. Those limitations remain explicit output fields, including `receipt_contents_independently_verified:false`, `attempt_inventory_origin_independently_verified:false`, `complete_lifetime_accounting:false` and `launch_authorized:false`.

The test helper constructs its expected inventory from synthetic fixtures. That is appropriate for testing a contract, but it is not evidence of independent custody for a real campaign. A real acquisition inventory must be retained independently and reconciled against execution/provider records. Removing an attempt and also rewriting every supposedly independent record cannot be detected by local consistency checks alone.

Unknown currency cost, energy and FLOPs must remain unknown until measured or independently substantiated. A fully specified reservation does not establish that training exposure is adequate. A complete shadow comparison still trains every arm; it supplies no direct evidence of avoided training costs.

## Reviewed file digests

| File | SHA256 |
|---|---|
| `resources.py` | `5798fdddec8db4e5cfb92f35999860ded13c470bb882da56811be08456550e2e` |
| `test_resources.py` | `33878a05fce5d7dcd8b466d0195b0bca3a79e3ff01e4634ef3e8e47f360311e3` |

Later changes require rechecking affected conclusions and updating these digests.
