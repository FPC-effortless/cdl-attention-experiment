"""Declared all-arm resource reservation and measured-cost reconciliation.

No scheduler, training API, price lookup, or model outcome input is present.
Null means unknown. Monetary accounting never adds phase costs to an inclusive
allocation bill. Scientific adequacy and external receipt truth are not inferred.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math

PHASES = ("preflight", "bootstrap", "compilation", "warmup", "training",
          "evaluation", "checkpoint", "logging", "restart", "idle", "teardown")
NON_GPU_CATEGORIES = ("cpu_control", "selector_development", "selector_fit",
                      "selector_inference", "data_preparation", "storage",
                      "network", "independent_confirmation")
QKEYS = {"value", "status", "evidence"}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _number(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value) and value >= 0
    except OverflowError:
        return False


def _integer(value, minimum=0):
    return type(value) is int and _number(value) and value >= minimum


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _finite_output(value, path="result"):
    """Fail closed on arithmetic overflow, including finite-input sum/product overflow."""
    if type(value) in (int, float):
        _require(_number(value), f"Derived non-finite or negative quantity: {path}")
    elif isinstance(value, dict):
        for key, item in value.items():
            _finite_output(item, path + "." + key)
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            _finite_output(item, f"{path}[{i}]")


def _expected_attempts(manifest, campaign_id, allocation_ids, invoice_line_ids, blockers):
    """Bind to a separately supplied canonical manifest; do not certify its origin."""
    if manifest is None:
        blockers.append("independent_attempt_and_invoice_inventory_missing")
        return False, None
    keys = {"schema", "campaign_id", "allocation_ids", "invoice_line_ids", "source_sha256"}
    _require(isinstance(manifest, dict) and set(manifest) == keys, "Malformed expected attempt inventory")
    _require(manifest["schema"] == "cog-shadow-attempt-inventory-v1", "Invalid expected attempt inventory schema")
    for name in ("allocation_ids", "invoice_line_ids"):
        ids = manifest[name]
        _require(isinstance(ids, list) and all(_text(x) for x in ids) and len(ids) == len(set(ids)),
                 f"Invalid or duplicate expected inventory: {name}")
    body = {k: v for k, v in manifest.items() if k != "source_sha256"}
    expected_hash = hashlib.sha256((json.dumps(body, sort_keys=True, separators=(",", ":"),
                                               ensure_ascii=False, allow_nan=False) + "\n").encode()).hexdigest()
    _require(manifest["source_sha256"] == expected_hash, "Expected inventory canonical source digest mismatch")
    matches = (manifest["campaign_id"] == campaign_id
               and set(manifest["allocation_ids"]) == set(allocation_ids)
               and set(manifest["invoice_line_ids"]) == set(invoice_line_ids))
    if not matches:
        blockers.append("attempt_or_invoice_inventory_differs_from_expected_manifest")
    return matches, expected_hash


def unknown():
    return {"value": None, "status": "unknown", "evidence": None}


def declared(value, evidence="SYNTHETIC fixture declaration", status="estimate"):
    return {"value": value, "status": status, "evidence": evidence}


def _quantity(record, label, blockers):
    _require(isinstance(record, dict) and set(record) == QKEYS, f"Malformed quantity: {label}")
    status, value = record["status"], record["value"]
    _require(status in {"unknown", "estimate", "measured", "not_applicable"}, f"Invalid status: {label}")
    if status == "unknown":
        _require(value is None, f"Unknown must remain null: {label}")
        blockers.append(label)
        return None
    _require(_number(value) and _text(record["evidence"]), f"Quantity requires finite value and evidence: {label}")
    if status == "not_applicable":
        _require(value == 0, f"Not-applicable quantity must be zero: {label}")
    return float(value)


def _inventory_pairs(inventory):
    result = []
    for row in inventory:
        if isinstance(row, dict):
            _require(set(row) == {"config_id", "seed"}, "Expected inventory fields invalid")
            pair = (row["config_id"], row["seed"])
        else:
            _require(isinstance(row, (list, tuple)) and len(row) == 2, "Expected inventory row invalid")
            pair = tuple(row)
        _require(_text(pair[0]) and _integer(pair[1]), "Expected inventory requires bound ID/seed")
        result.append(pair)
    _require(len(result) == len(set(result)), "Expected inventory contains duplicates")
    return set(result)


def assess_resources(ledger: dict, expected_inventory=None, expected_attempt_inventory=None) -> dict:
    """Validate declarations, reconcile exclusive allocations, and expose unknowns.

    ``expected_inventory`` is a list of (config_id, seed) pairs or dictionaries
    with those two keys. Invalid declarations raise ValueError. Explicit pending
    fields return blockers and null totals rather than masquerading as zero.
    Actual measured completeness additionally requires a separately retained
    expected allocation/invoice inventory. Its origin remains externally audited.
    """
    keys = {"schema", "campaign_id", "purpose", "currency", "synthetic_only", "cost_scope",
            "budget_credit_fraction", "realized_savings_fraction", "adequacy",
            "fits", "pools", "allocations", "non_gpu_charges", "funding",
            "training_flops", "energy_joules"}
    _require(isinstance(ledger, dict) and set(ledger) == keys, "Unexpected or missing ledger fields")
    _require(ledger["schema"] == "cog-shadow-resource-v1" and _text(ledger["campaign_id"]), "Invalid ledger identity")
    purpose = ledger["purpose"]
    _require(purpose in {"reservation", "measured"}, "Ledger purpose must distinguish reservation from measured")
    _require(_text(ledger["currency"]), "Single explicit currency required")
    _require(ledger["cost_scope"] == "specified_campaign_incremental", "Keep historical acquisition/amortization separate from this campaign ledger")
    _require(type(ledger["synthetic_only"]) is bool, "Synthetic declaration required")
    _require(type(ledger["budget_credit_fraction"]) in (int, float) and ledger["budget_credit_fraction"] == 0,
             "Shadow simulated savings receive zero budget credit")
    _require(ledger["realized_savings_fraction"] is None, "Shadow cannot claim realized savings")
    blockers, metric_gaps = [], []
    adequacy = ledger["adequacy"]
    _require(isinstance(adequacy, dict) and set(adequacy) == {"status", "rationale", "evidence"}, "Malformed adequacy declaration")
    _require(adequacy["status"] in {"unknown", "reviewed"}, "Invalid adequacy status")
    adequate = adequacy["status"] == "reviewed"
    if adequate:
        _require(_text(adequacy["rationale"]) and _text(adequacy["evidence"]), "Reviewed adequacy requires rationale and evidence")

    _require(isinstance(ledger["fits"], list) and ledger["fits"], "All-arm fit inventory required")
    fits, bound_pairs = {}, set()
    fit_keys = {"fit_id", "config_id", "seed", "exposure_unit", "required_training_targets",
                "required_memory_examples", "retry_allowance_attempts", "retry_rationale",
                "completion_status", "completed_training_targets", "completed_memory_examples"}
    for f in ledger["fits"]:
        _require(isinstance(f, dict) and set(f) == fit_keys, "Malformed fit inventory row")
        fid = f["fit_id"]
        _require(_text(fid) and fid not in fits and _text(f["config_id"]), "Invalid or duplicate fit identity")
        fits[fid] = f
        if f["seed"] is None:
            blockers.append(f"fit:{fid}:seed")
        else:
            _require(_integer(f["seed"]), "Invalid seed")
            pair = (f["config_id"], f["seed"])
            _require(pair not in bound_pairs, "Duplicate candidate/seed obligation")
            bound_pairs.add(pair)
        unit = f["exposure_unit"]
        _require(unit is None or unit in {"utf8_byte_targets", "subword_targets"}, "Explicit target unit required; bytes and tokens cannot be interchanged")
        if unit is None:
            blockers.append(f"fit:{fid}:exposure_unit")
        for field, minimum in (("required_training_targets", 1), ("required_memory_examples", 0), ("retry_allowance_attempts", 0)):
            value = f[field]
            if value is None:
                blockers.append(f"fit:{fid}:{field}")
            else:
                _require(_integer(value, minimum), f"Invalid fit quantity: {field}")
        if f["retry_allowance_attempts"] is not None:
            _require(_text(f["retry_rationale"]), "Retry limit requires a rationale, including zero allowance")
        _require(f["completion_status"] in {"unstarted", "complete", "failed", "incomplete"}, "Invalid fit completion status")
        for field in ("completed_training_targets", "completed_memory_examples"):
            _require(f[field] is None or _integer(f[field]), "Invalid scientific exposure counter")
        if purpose == "reservation":
            _require(f["completion_status"] == "unstarted" and f["completed_training_targets"] is None
                     and f["completed_memory_examples"] is None, "Prospective reservation must not contain completed-fit claims")
    if expected_inventory is not None and bound_pairs != _inventory_pairs(expected_inventory):
        blockers.append("cohort_does_not_match_expected_inventory")

    _require(isinstance(ledger["pools"], list), "Hardware pools must be a list")
    pools = {}
    for p in ledger["pools"]:
        _require(isinstance(p, dict) and set(p) == {"pool_id", "hardware", "device_capacity"}, "Malformed hardware pool")
        pid = p["pool_id"]
        _require(_text(pid) and pid not in pools, "Duplicate or missing hardware pool ID")
        _require(p["hardware"] is None or _text(p["hardware"]), "Invalid hardware name")
        _require(p["device_capacity"] is None or _integer(p["device_capacity"], 1), "Invalid device capacity")
        if p["hardware"] is None or p["device_capacity"] is None:
            blockers.append(f"pool:{pid}:hardware_or_capacity")
        pools[pid] = p

    _require(isinstance(ledger["allocations"], list), "Allocations must be a list")
    allocation_keys = {"allocation_id", "fit_id", "attempt_index", "status", "pool_id", "device_count",
                       "start_seconds", "end_seconds", "billed_seconds", "phases", "billing"}
    allocations, events, attempts = {}, {pid: [] for pid in pools}, {fid: [] for fid in fits}
    allocation_costs = {}
    gpu_known = allocated_known = train_known = billed_known = 0.0
    gpu_missing = False
    measured_bill = purpose == "measured"
    receipt_lines = set()
    for a in ledger["allocations"]:
        _require(isinstance(a, dict) and set(a) == allocation_keys, "Malformed allocation; phase amounts must not be added to allocation bills")
        aid = a["allocation_id"]
        _require(_text(aid) and aid not in allocations, "Duplicate allocation ID")
        allocations[aid] = a
        fid = a["fit_id"]
        _require(fid is None or fid in fits, "Allocation refers to undeclared fit")
        _require(_integer(a["attempt_index"], 0 if fid is None else 1), "Invalid attempt index")
        if fid is None:
            _require(a["attempt_index"] == 0, "Shared allocation must use attempt index zero")
        else:
            attempts[fid].append(a)
        _require(a["status"] in {"reserved", "complete", "failed", "incomplete"}, "Invalid allocation status")
        if purpose == "reservation":
            _require(a["status"] == "reserved", "Reservation cannot include measured completion claims")
        else:
            _require(a["status"] != "reserved", "Measured ledger cannot treat a reserved attempt as actual execution")
        _require(a["pool_id"] in pools, "Allocation hardware pool missing")
        count, start, end, billed = (a[k] for k in ("device_count", "start_seconds", "end_seconds", "billed_seconds"))
        _require(count is None or _integer(count, 1), "Invalid device count")
        for field in ("start_seconds", "end_seconds", "billed_seconds"):
            _require(a[field] is None or _number(a[field]), f"Invalid allocation time: {field}")
        clock_known = count is not None and start is not None and end is not None
        elapsed = None
        if start is not None and end is not None:
            _require(end >= start, "Allocation ends before it starts")
            elapsed = end - start
        if clock_known:
            allocated_known += count * elapsed
            events[a["pool_id"]].extend([(start, count), (end, -count)])
        else:
            blockers.append(f"allocation:{aid}:clock_or_device_count")
        if billed is None:
            blockers.append(f"allocation:{aid}:billed_seconds")
        elif elapsed is not None:
            _require(billed + 1e-8 >= elapsed, "Billed duration is shorter than declared allocation; represent credits separately outside this reservation")
        if billed is not None and count is not None:
            billed_known += count * billed
        phases = a["phases"]
        _require(isinstance(phases, dict) and set(phases) == set(PHASES), "Every exclusive phase must be declared")
        phase_values = {p: _quantity(phases[p], f"allocation:{aid}:phase:{p}", blockers) for p in PHASES}
        if purpose == "measured" and any(q["status"] not in {"measured", "not_applicable"} for q in phases.values()):
            blockers.append(f"allocation:{aid}:phase_times_not_measured")
        if all(v is not None for v in phase_values.values()) and elapsed is not None:
            _require(abs(sum(phase_values.values()) - elapsed) <= 1e-7 * max(1, elapsed), "Exclusive phases do not reconcile to allocation duration")
        if fid is None:
            _require(phase_values["training"] in (None, 0), "Shared setup cannot hide per-fit training cost")
        elif count is not None and phase_values["training"] is not None:
            train_known += count * phase_values["training"]
        if fid is not None and (purpose == "reservation" or a["status"] == "complete"):
            _require(phase_values["training"] is None or phase_values["training"] > 0,
                     "A complete fit or reserved full attempt requires positive training time")
        b = a["billing"]
        _require(isinstance(b, dict) and set(b) == {"method", "rate_per_device_hour", "invoice_amount", "invoice_line_id"}, "Malformed exclusive billing method")
        _require(b["method"] in {None, "rate", "invoice"}, "Unknown billing method")
        rate = _quantity(b["rate_per_device_hour"], f"allocation:{aid}:rate", [])
        invoice = _quantity(b["invoice_amount"], f"allocation:{aid}:invoice", [])
        if b["method"] == "rate":
            _require(invoice is None, "Do not add invoice to a rate-derived allocation charge")
            amount = None if rate is None or count is None or billed is None else rate * count * billed / 3600
            if purpose == "measured":
                blockers.append(f"allocation:{aid}:actual_invoice_missing")
                measured_bill = False
        elif b["method"] == "invoice":
            _require(rate is None, "Choose invoice or rate billing; auxiliary rate quotes belong outside the charged ledger")
            amount = invoice
            if invoice is not None:
                _require(_text(b["invoice_line_id"]) and b["invoice_line_id"] not in receipt_lines, "Duplicate or missing invoice line identity")
                receipt_lines.add(b["invoice_line_id"])
                if purpose == "measured" and b["invoice_amount"]["status"] != "measured":
                    blockers.append(f"allocation:{aid}:invoice_not_measured")
                    measured_bill = False
        else:
            _require(rate is None and invoice is None, "Unselected billing method cannot contain a charge")
            amount = None
        if amount is None:
            blockers.append(f"allocation:{aid}:charge")
            gpu_missing = True
        else:
            gpu_known += amount
        allocation_costs[aid] = amount
    for pid, pool_events in events.items():
        capacity = pools[pid]["device_capacity"]
        if capacity is None:
            continue
        active = 0
        for _, delta in sorted(pool_events, key=lambda x: (x[0], x[1])):
            active += delta
            _require(active <= capacity, f"Oversubscribed hardware pool: {pid}")

    per_fit, complete = [], True
    for fid, f in fits.items():
        blocks = sorted(attempts[fid], key=lambda a: a["attempt_index"])
        indexes = sorted(a["attempt_index"] for a in blocks)
        _require(len(indexes) == len(set(indexes)), "Duplicate fit attempt; pool lifecycle must be accounted once")
        if indexes:
            _require(indexes == list(range(1, max(indexes) + 1)), "Attempt sequence has gaps")
        allowance = f["retry_allowance_attempts"]
        if not blocks:
            blockers.append(f"fit:{fid}:no_allocation")
        if purpose == "reservation" and allowance is not None and len(blocks) != allowance + 1:
            blockers.append(f"fit:{fid}:retry_reservation_incomplete")
        if purpose == "measured" and allowance is not None and len(blocks) > allowance + 1:
            blockers.append(f"fit:{fid}:retry_allowance_exceeded")
        fulfilled = f["completion_status"] == "complete"
        if fulfilled:
            for req, actual in (("required_training_targets", "completed_training_targets"), ("required_memory_examples", "completed_memory_examples")):
                if f[req] is None or f[actual] is None or f[actual] < f[req]:
                    fulfilled = False
            if not blocks or blocks[-1]["status"] != "complete":
                fulfilled = False
        complete = complete and fulfilled
        fit_costs = [allocation_costs[a["allocation_id"]] for a in blocks]
        fit_times = [None if any(a[k] is None for k in ("device_count", "start_seconds", "end_seconds"))
                     else a["device_count"] * (a["end_seconds"] - a["start_seconds"]) for a in blocks]
        per_fit.append({"fit_id": fid, "config_id": f["config_id"], "seed": f["seed"],
                        "attempts_accounted": len(blocks), "completion_exposure_fulfilled": fulfilled,
                        "failed_attempts": sum(a["status"] == "failed" for a in blocks),
                        "allocation_ids": [a["allocation_id"] for a in blocks],
                        "allocated_gpu_seconds": sum(fit_times) if blocks and all(x is not None for x in fit_times) else None,
                        "gpu_cost_including_all_attempts": sum(fit_costs) if blocks and all(x is not None for x in fit_costs) else None,
                        "required_training_targets": f["required_training_targets"],
                        "required_memory_examples": f["required_memory_examples"],
                        "completed_training_targets": f["completed_training_targets"],
                        "completed_memory_examples": f["completed_memory_examples"],
                        "exposure_unit": f["exposure_unit"]})

    _require(isinstance(ledger["non_gpu_charges"], list), "Non-GPU charge inventory required")
    covered, charge_ids, non_gpu_known, non_gpu_missing = set(), set(), 0.0, False
    resource_known = {"cpu_core_seconds": 0.0, "storage_byte_seconds": 0.0, "transfer_bytes": 0.0}
    charge_keys = {"charge_id", "covered_categories", "currency", "amount", "invoice_line_id",
                   "cpu_core_seconds", "storage_byte_seconds", "transfer_bytes"}
    for c in ledger["non_gpu_charges"]:
        _require(isinstance(c, dict) and set(c) == charge_keys, "Malformed non-GPU charge")
        _require(_text(c["charge_id"]) and c["charge_id"] not in charge_ids, "Duplicate non-GPU charge")
        charge_ids.add(c["charge_id"])
        cats = c["covered_categories"]
        _require(isinstance(cats, list) and cats and all(x in NON_GPU_CATEGORIES for x in cats)
                 and len(cats) == len(set(cats)) and not covered.intersection(cats), "Overlapping or unknown cost coverage")
        covered.update(cats)
        _require(c["currency"] == ledger["currency"], "Mixed currencies require an independently pinned conversion before input")
        amount = _quantity(c["amount"], f"charge:{c['charge_id']}:amount", blockers)
        if amount is None:
            non_gpu_missing = True
        else:
            non_gpu_known += amount
            if c["amount"]["status"] == "measured":
                _require(_text(c["invoice_line_id"]) and c["invoice_line_id"] not in receipt_lines, "Duplicate or missing non-GPU invoice line identity")
                receipt_lines.add(c["invoice_line_id"])
            if purpose == "measured" and c["amount"]["status"] not in {"measured", "not_applicable"}:
                blockers.append(f"charge:{c['charge_id']}:not_measured")
                measured_bill = False
        for field in resource_known:
            value = _quantity(c[field], f"charge:{c['charge_id']}:{field}", metric_gaps)
            if purpose == "measured" and c[field]["status"] == "estimate":
                metric_gaps.append(f"charge:{c['charge_id']}:{field}:estimated_not_measured")
            if value is not None:
                resource_known[field] += value
    missing_cats = set(NON_GPU_CATEGORIES) - covered
    if missing_cats:
        blockers.extend("missing_category:" + c for c in sorted(missing_cats))
        non_gpu_missing = True

    flops = _quantity(ledger["training_flops"], "training_flops", metric_gaps)
    energy = _quantity(ledger["energy_joules"], "energy_joules", metric_gaps)
    for field in ("training_flops", "energy_joules"):
        if purpose == "measured" and ledger[field]["status"] == "estimate":
            metric_gaps.append(field + ":estimated_not_measured")
    funding = ledger["funding"]
    _require(isinstance(funding, dict) and set(funding) == {"cap_amount", "currency", "status", "evidence"}, "Malformed funding declaration")
    _require(funding["currency"] == ledger["currency"], "Funding currency differs")
    _require(funding["status"] in {"unknown", "reserved"}, "Invalid funding status")
    if funding["status"] == "unknown":
        _require(funding["cap_amount"] is None, "Unknown funding must stay null")
        if purpose == "reservation":
            blockers.append("funding_not_reserved")
    else:
        _require(_number(funding["cap_amount"]) and _text(funding["evidence"]), "Reserved funding needs numeric cap and evidence")
    known_subtotal = gpu_known + non_gpu_known
    if funding["cap_amount"] is not None and known_subtotal > funding["cap_amount"] + 1e-8:
        blockers.append("funding_cap_exceeded")
    total = None if gpu_missing or non_gpu_missing or not allocations else known_subtotal
    declared_costs_complete = not blockers and total is not None
    expected_manifest_bound, expected_manifest_sha = False, None
    if purpose == "measured" or expected_attempt_inventory is not None:
        expected_manifest_bound, expected_manifest_sha = _expected_attempts(
            expected_attempt_inventory, ledger["campaign_id"], allocations, receipt_lines, blockers)
    complete_costs = not blockers and total is not None
    if purpose == "measured":
        complete_costs = complete_costs and measured_bill
    reservation_ready = purpose == "reservation" and complete_costs
    completion_ready = purpose == "measured" and complete and complete_costs
    declared_metric_gaps = [x for x in metric_gaps if not x.endswith(":estimated_not_measured")]
    resource_clock_gaps = [x for x in blockers if ":clock_or_device_count" in x or ":billed_seconds" in x
                           or ":hardware_or_capacity" in x or ":phase:" in x]
    resource_inventory_gaps = [x for x in blockers if x.startswith("missing_category:")
                               or x.endswith(":no_allocation") or x.endswith(":retry_reservation_incomplete")
                               or x in {"cohort_does_not_match_expected_inventory",
                                        "attempt_or_invoice_inventory_differs_from_expected_manifest"}]
    if purpose == "measured":
        resource_inventory_gaps.extend(f"fit:{fid}:{field}_missing" for fid, f in fits.items()
                                       for field in ("completed_training_targets", "completed_memory_examples")
                                       if f[field] is None)
    declared_resources_complete = not declared_metric_gaps and not resource_clock_gaps and not resource_inventory_gaps
    measured_resources_complete = (purpose == "measured" and declared_resources_complete and not metric_gaps
                                   and expected_manifest_bound
                                   and not any(":phase_times_not_measured" in x for x in blockers))
    result = {"schema": "cog-shadow-resource-assessment-v1", "campaign_id": ledger["campaign_id"],
            "purpose": purpose, "synthetic_only": ledger["synthetic_only"], "cost_scope": ledger["cost_scope"],
            "status": "complete_declared_reservation" if reservation_ready else "complete_declared_measured_costs" if completion_ready else "incomplete",
            "reservation_ready": reservation_ready, "completion_ready": completion_ready,
            "costs_complete": complete_costs, "adequacy_declared_reviewed": adequate,
            "declared_costs_complete": declared_costs_complete,
            "declared_total_cost": total if declared_costs_complete else None,
            "adequacy_independently_verified": False, "receipt_contents_independently_verified": False,
            "attempt_inventory_independently_bound": expected_manifest_bound,
            "expected_attempt_inventory_sha256": expected_manifest_sha,
            "attempt_inventory_origin_independently_verified": False,
            "complete_lifetime_accounting": False,
            "resource_metrics_declared_complete": declared_resources_complete,
            "resource_measurements_complete": measured_resources_complete,
            "resource_metrics_complete": measured_resources_complete if purpose == "measured" else declared_resources_complete,
            "resource_inventory_gaps": sorted(set(resource_inventory_gaps)),
            "blockers": sorted(set(blockers)), "resource_metric_gaps": sorted(set(metric_gaps)),
            "currency": ledger["currency"], "known_cost_subtotal": known_subtotal,
            "total_cost": total if complete_costs else None,
            "shared_gpu_cost_known_subtotal": sum(allocation_costs[a["allocation_id"]] or 0 for a in allocations.values() if a["fit_id"] is None),
            "non_gpu_cost_known_subtotal": non_gpu_known,
            "allocated_gpu_seconds_known_subtotal": allocated_known,
            "billed_gpu_seconds_known_subtotal": billed_known,
            "training_gpu_seconds_known_subtotal": train_known,
            "cpu_core_seconds_known_subtotal": resource_known["cpu_core_seconds"],
            "storage_byte_seconds_known_subtotal": resource_known["storage_byte_seconds"],
            "transfer_bytes_known_subtotal": resource_known["transfer_bytes"],
            "training_flops": flops, "energy_joules": energy,
            "planned_or_accounted_fits": len(fits), "per_fit": per_fit,
            "budget_credit_fraction": 0.0, "realized_savings_fraction": None,
            "launch_authorized": False,
            "claims_limit": "Declaration and separately supplied inventory binding only; source independence, invoice truth, lifetime cost, scientific adequacy, future completion and savings are not attested"}
    _finite_output(result)
    return result


def _fit(fid, cid, seed):
    return {"fit_id": fid, "config_id": cid, "seed": seed, "exposure_unit": None,
            "required_training_targets": None, "required_memory_examples": None,
            "retry_allowance_attempts": None, "retry_rationale": None,
            "completion_status": "unstarted", "completed_training_targets": None,
            "completed_memory_examples": None}


def _allocation(aid, fid):
    return {"allocation_id": aid, "fit_id": fid, "attempt_index": 0 if fid is None else 1,
            "status": "reserved", "pool_id": "unbound_gpu_pool", "device_count": None,
            "start_seconds": None, "end_seconds": None, "billed_seconds": None,
            "phases": {p: unknown() for p in PHASES},
            "billing": {"method": None, "rate_per_device_hour": unknown(), "invoice_amount": unknown(), "invoice_line_id": None}}


def structure003_template():
    """Minimum four-arm/three-seed planning slots, explicitly not a bound campaign."""
    fits = [_fit(f"{cid}-unassigned-seed-slot-{slot}", cid, None)
            for cid in ("native_all_h", "rotation", "anisotropic", "gqa") for slot in (1, 2, 3)]
    return {"schema": "cog-shadow-resource-v1", "campaign_id": "COG-STRUCTURE-003-UNBOUND-MINIMUM-PLAN",
            "purpose": "reservation", "currency": "USD", "synthetic_only": False,
            "cost_scope": "specified_campaign_incremental",
            "budget_credit_fraction": 0.0, "realized_savings_fraction": None,
            "adequacy": {"status": "unknown", "rationale": None, "evidence": None}, "fits": fits,
            "pools": [{"pool_id": "unbound_gpu_pool", "hardware": None, "device_capacity": None}],
            "allocations": [_allocation("shared-preparation-UNBOUND", None)] + [_allocation("allocation-" + f["fit_id"], f["fit_id"]) for f in fits],
            "non_gpu_charges": [{"charge_id": c + "-UNBOUND", "covered_categories": [c], "currency": "USD",
                                 "amount": unknown(), "invoice_line_id": None,
                                 "cpu_core_seconds": unknown(), "storage_byte_seconds": unknown(), "transfer_bytes": unknown()}
                                for c in NON_GPU_CATEGORIES],
            "funding": {"cap_amount": None, "currency": "USD", "status": "unknown", "evidence": None},
            "training_flops": unknown(), "energy_joules": unknown()}


def synthetic_fixture(expected_inventory=None):
    """Fictional complete reservation for contract tests, not a budget suggestion."""
    pairs = [("alpha", 11), ("beta", 11), ("gamma", 11)] if expected_inventory is None else sorted(_inventory_pairs(expected_inventory))
    ledger = structure003_template()
    ledger["campaign_id"] = "SYNTHETIC-RESOURCE-CONTRACT-NOT-A-MODEL-RUN"
    ledger["synthetic_only"] = True
    ledger["adequacy"] = {"status": "reviewed", "rationale": "Fictional contract fixture only", "evidence": "SYNTHETIC-NOT-SCIENTIFIC-QUALIFICATION"}
    ledger["fits"] = [_fit(f"fit-{i}", cid, seed) for i, (cid, seed) in enumerate(pairs)]
    for f in ledger["fits"]:
        f.update(exposure_unit="utf8_byte_targets", required_training_targets=1000, required_memory_examples=100,
                 retry_allowance_attempts=1, retry_rationale="Synthetic reservation pays for one complete retry per fit")
    ledger["pools"] = [{"pool_id": "unbound_gpu_pool", "hardware": "SYNTHETIC-DEVICE", "device_capacity": 2}]
    blocks = [_allocation("shared-fixture-bootstrap", None)]
    for f in ledger["fits"]:
        for attempt in (1, 2):
            a = _allocation(f["fit_id"] + f"-attempt-{attempt}", f["fit_id"])
            a["attempt_index"] = attempt
            blocks.append(a)
    for index, a in enumerate(blocks):
        a.update(device_count=2, start_seconds=index * 60, end_seconds=(index + 1) * 60, billed_seconds=60)
        a["phases"] = {p: declared(0, "Explicit synthetic zero-duration phase") for p in PHASES}
        a["phases"]["bootstrap" if a["fit_id"] is None else "training"] = declared(60)
        a["billing"]["method"] = "rate"
        a["billing"]["rate_per_device_hour"] = declared(3)
    ledger["allocations"] = blocks
    for c in ledger["non_gpu_charges"]:
        c["amount"] = declared(0.25)
        for field in ("cpu_core_seconds", "storage_byte_seconds", "transfer_bytes"):
            c[field] = declared(0, "Explicit synthetic zero resource count")
    ledger["funding"] = {"cap_amount": 1000, "currency": "USD", "status": "reserved", "evidence": "SYNTHETIC declaration only"}
    ledger["training_flops"] = declared(1000, "Synthetic numeric contract, not COG FLOPs")
    ledger["energy_joules"] = declared(1000, "Synthetic numeric contract, not power measurement")
    return ledger
