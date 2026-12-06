"""Reproducible TRAIN/DEV-only COG-021 payload diagnosis and output-head repair.

Run from any directory. No TEST split, optimizer, GPU launch, or original-file
mutation is reachable from this runner. The validation phase requires the
completed selection seal for all three original seeds.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import platform
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "cog-query-supervision-021"
BINDING = HERE.parent / "cog-query-binding-022"
sys.path.insert(0, str(BINDING))
from verify_source import assert_pins
assert_pins(PARENT)
sys.path.insert(0, str(PARENT))
import data as data021
import models as models021
from diagnose_frozen021 import read_verified_archive, checkpoint_for_seed, SEEDS
sys.path.insert(0, str(HERE))
from payload_transfer import trace_model, exact_transfer, residual_reconstruction, decode_messages
from protected_ridge import fit_delta, protection_complement

GAMMAS = (0.0001, 0.01, 1.0)
ALPHAS = (0.0, 0.25, 0.5, 1.0)
RTOL = 1e-7
TOL = 2e-5
PANELS = {
    "historical": ("dev", 300001, 128),
    "fit": ("train", 0, 2048),
    "anchors": ("train", 4300001, 128),
    "calibration": ("dev", 1300001, 256),
    "validation": ("dev", 2300001, 256),
    "retention": ("dev", 3300001, 256),
}
_original_canonical = data021.canonical_split


def guarded_split(name):
    if name not in ("train", "dev"):
        raise RuntimeError(f"protected split access is forbidden in this diagnostic: {name}")
    return _original_canonical(name)


# Fail closed even if an imported helper tries to resolve a TEST alias.
data021.canonical_split = guarded_split


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def tensor_digest(t):
    return sha(t.detach().cpu().contiguous().numpy().tobytes())


def weights_digest(model):
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def augmented(features):
    return torch.cat((features.double(), torch.ones(*features.shape[:-1], 1, dtype=torch.float64)), -1)


def load_model(store, manifest, seed, family="cog"):
    if family == "cog":
        weights, identity = checkpoint_for_seed(store, manifest, seed)
    else:
        suffix = f"/{family}_labels100_seed{seed}/terminal.pt"
        matches = [m for m in manifest["members"] if m["name"].endswith(suffix)]
        if len(matches) != 1:
            raise RuntimeError(f"not one exact checkpoint: {suffix}")
        identity = {k: matches[0][k] for k in ("name", "sha256", "bytes")}
        raw = store.read(identity["name"])
        if sha(raw) != identity["sha256"]:
            raise RuntimeError("checkpoint identity drift")
        weights = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")["model"]
    model = models021.make_model(family, seed, data021.VOCAB_SIZE)
    model.load_state_dict(weights, strict=True)
    model.eval().requires_grad_(False)
    return model, identity


class InputAudit:
    """Compare actual serialized inputs across panels, not only RNG names."""
    def __init__(self):
        self.inputs = {}
        self.families = {}
        self.rows = []

    def record(self, batch, seed, panel, records, view):
        namespace = (seed, panel, records)
        tape = hashlib.sha256()
        unique, within = set(), 0
        for k, v, q, fid in zip(batch.k.tolist(), batch.v.tolist(), batch.tokens.tolist(), batch.family_ids):
            raw = bytes((len(k), *k, *v, *q))
            digest = sha(raw)
            tape.update(raw)
            if digest in self.inputs and self.inputs[digest] != namespace:
                raise RuntimeError(f"cross-panel input collision {namespace} vs {self.inputs[digest]}")
            if fid in self.families and self.families[fid] != namespace:
                raise RuntimeError("cross-panel base-family collision")
            self.inputs[digest] = namespace
            self.families[fid] = namespace
            within += digest in unique
            unique.add(digest)
        self.rows.append({"seed": seed, "panel": panel, "records": records, "view": view,
                          "rows": len(batch.family_ids), "input_sha256": tape.hexdigest(),
                          "within_view_duplicates": within})

    def receipt(self):
        return {"panels": self.rows, "cross_panel_input_collisions": 0,
                "cross_panel_family_collisions": 0,
                "distinct_input_hashes": len(self.inputs),
                "distinct_family_ids": len(self.families),
                "allowed_splits": ["train", "dev"],
                "protected_test_generated_or_evaluated": False}


def make_batch(seed, panel, records, view, audit):
    split, offset, families = PANELS[panel]
    batch = data021.make_family_batch(seed + offset, families, records, split, view)
    audit.record(batch, seed, panel, records, view)
    return batch


def score(logits, labels, aggregate_logits=None, baseline=None, raw=False):
    """View-major tensors; dependent views stay together in strict outcomes."""
    pred = logits.argmax(-1)
    correct = pred.eq(labels)
    pairs = correct.all(-1)
    strict = pairs.all(0)
    out = {"families": labels.shape[1], "views": labels.shape[0],
           "strict_complete": int(strict.sum()),
           "base_pairs": int(pairs[0].sum()),
           "all_view_pairs": int(pairs.sum()),
           "individual_correct": int(correct.sum()),
           "per_view_pairs": pairs.sum(1).tolist()}
    if aggregate_logits is not None:
        out["aggregate_correct"] = int(aggregate_logits.argmax(-1).eq(labels.sum(-1) % 8).sum())
    if baseline is not None:
        bp = baseline.argmax(-1)
        bc = bp.eq(labels).all(-1)
        bs = bc.all(0)
        out["retention_vs_native"] = {
            "all_request_prediction_agreement": int(pred.eq(bp).all(-1).sum()),
            "native_correct_requests": int(bc.sum()),
            "native_correct_to_wrong_requests": int((bc & ~pairs).sum()),
            "native_wrong_to_correct_requests": int((~bc & pairs).sum()),
            "native_correct_families": int(bs.sum()),
            "native_correct_to_wrong_families": int((bs & ~strict).sum()),
            "native_wrong_to_correct_families": int((~bs & strict).sum()),
            "max_abs_logit_change": float((logits - baseline).abs().max()),
        }
    if raw:
        out.update(predictions=pred.tolist(), strict_correct=strict.tolist(),
                   pair_correct=pairs.tolist())
    return out


def qstats(values):
    t = torch.tensor(values, dtype=torch.float64)
    if not len(values):
        return {"n": 0}
    qs = torch.quantile(t, torch.tensor([.05, .5, .95], dtype=torch.float64))
    return {"n": len(values), "mean": float(t.mean()), "p05": float(qs[0]),
            "median": float(qs[1]), "p95": float(qs[2])}


def transfer_details(trace, batch, seed, panel, records, view, max_errors):
    exact = exact_transfer(trace["keys"], trace["payloads"], trace["betas"],
                           trace["reads"], trace["initial_memory"])
    residual = residual_reconstruction(trace["keys"], trace["betas"], trace["residuals"],
                                       trace["reads"], trace["initial_memory"])
    errors = {
        "payload_reconstruction": float((exact["reconstruction"] - trace["native_message"].double()).abs().max()),
        "residual_reconstruction": float((residual["reconstruction"] - trace["native_message"].double()).abs().max()),
        "query_effect": float((trace["query_effect"] - trace["measured_query_effect"]).abs().max()),
    }
    for name, value in errors.items():
        max_errors[name] = max(max_errors.get(name, 0), value)
        if value > TOL:
            raise RuntimeError(f"fixed reconstruction tolerance failed: {name}={value}")
    coeff = exact["coeff"]
    ix = batch.contributors
    clean = trace["payloads"].gather(1, ix[..., None].expand(-1, -1, 8)).double()
    selected_coeff = coeff.gather(2, ix[..., None]).squeeze(-1)
    other_coeff = coeff.gather(2, ix.flip(-1)[..., None]).squeeze(-1)
    other_clean = clean.flip(1)
    selected = selected_coeff[..., None] * clean
    other = other_coeff[..., None] * other_clean
    query = coeff[:, :, -1, None] * trace["payloads"][:, -1, None, :].double()
    unrelated = exact["reconstruction"] - exact["initial_contribution"] - selected - other - query
    pre = exact_transfer(trace["keys"][:, :-1], trace["payloads"][:, :-1],
                         trace["betas"][:, :-1], trace["reads"], trace["initial_memory"])
    pre_selected = pre["coeff"].gather(2, ix[..., None]).squeeze(-1)
    support = trace["support_scores"].argmax(-1).eq(ix)
    correct = trace["value_logits"].argmax(-1).eq(batch.values)
    direct_coeff = torch.einsum("brk,btk->brt", trace["reads"].double(), trace["keys"].double())
    direct_coeff *= trace["betas"].squeeze(-1)[:, None, :].double()
    direct_selected = direct_coeff.gather(2, ix[..., None]).squeeze(-1)
    cosine = F.cosine_similarity(trace["native_message"].double(), clean, dim=-1)
    metrics = {
        "selected_coefficient": selected_coeff,
        "selected_coefficient_before_query": pre_selected,
        "selected_coefficient_at_write_no_later_erasure": direct_selected,
        "other_role_coefficient": other_coeff,
        "query_coefficient": coeff[:, :, -1],
        "selected_norm": selected.norm(dim=-1),
        "other_role_norm": other.norm(dim=-1),
        "unrelated_norm": unrelated.norm(dim=-1),
        "query_insertion_norm": trace["query_insertion"].double().norm(dim=-1),
        "query_erasure_norm": trace["query_erasure"].double().norm(dim=-1),
        "query_effect_norm": trace["query_effect"].double().norm(dim=-1),
        "native_to_clean_cosine": cosine,
        "native_to_clean_l2": (trace["native_message"].double() - clean).norm(dim=-1),
        "unrelated_over_selected_norm": unrelated.norm(dim=-1) / selected.norm(dim=-1).clamp_min(1e-12),
        "query_over_selected_norm": trace["query_effect"].double().norm(dim=-1) / selected.norm(dim=-1).clamp_min(1e-12),
    }
    rows = []
    metric_lists = {name: value.tolist() for name, value in metrics.items()}
    for b, family in enumerate(batch.family_ids):
        for role in range(2):
            rows.append({"seed": seed, "panel": panel, "records": records, "view": view,
                         "family_id": family, "role": role, "source_position": int(ix[b, role]),
                         "answer_correct": int(correct[b, role]), "support_correct": int(support[b, role]),
                         **{name: values[b][role] for name, values in metric_lists.items()}})
    return rows, selected.float(), unrelated.float()


@torch.inference_mode()
def collect_cog(model, seed, panel, records, audit, errors, transfer_rows, full=False, outdir=None):
    result = defaultdict(list)
    arms = defaultdict(list)
    aggregates = defaultdict(list)
    for view in range(5):
        batch = make_batch(seed, panel, records, view, audit)
        trace = trace_model(model, *batch.model_inputs())
        original = model(*batch.model_inputs())
        if not torch.equal(trace["value_logits"], original["values"]):
            raise RuntimeError("trace is not bitwise equal to original logits")
        if not torch.equal(trace["aggregate_logits"], original["aggregate"]):
            raise RuntimeError("trace aggregate parity failure")
        if not torch.equal(trace["support_scores"], original["support"]):
            raise RuntimeError("trace support parity failure")
        errors["bitwise_native_trace_batches"] = errors.get("bitwise_native_trace_batches", 0) + 1
        matrix = decode_messages(model, trace, trace["before_query_message"])
        result["X_native"].append(augmented(trace["features"]))
        result["X_matrix"].append(augmented(matrix["features"]))
        result["labels"].append(batch.values)
        result["native_logits"].append(trace["value_logits"])
        result["matrix_logits"].append(matrix["value_logits"])
        result["native_aggregate"].append(trace["aggregate_logits"])
        result["matrix_aggregate"].append(matrix["aggregate_logits"])
        result["support_correct"].append(trace["support_scores"].argmax(-1).eq(batch.contributors))
        result["clean"].append(trace["payloads"].gather(1, batch.contributors[..., None].expand(-1, -1, 8)))
        result["messages"].append(trace["native_message"])
        if panel == "fit":
            result["source_payloads"].append(trace["payloads"][:, :-1])
            result["source_values"].append(batch.v)
        if view == 0:
            family_ids = batch.family_ids
        if full:
            rows, selected, unrelated = transfer_details(trace, batch, seed, panel, records, view, errors)
            transfer_rows.extend(rows)
            variants = {"native": trace, "matrix_no_query": matrix,
                        "full_no_query_write": decode_messages(model, {**trace, "updated_recurrent": trace["prefix_recurrent"]}, trace["before_query_message"]),
                        "zero_messages": decode_messages(model, trace, torch.zeros_like(trace["native_message"])),
                        "swap_messages": decode_messages(model, trace, trace["native_message"].flip(1)),
                        "oracle_clean_payload": decode_messages(model, trace, result["clean"][-1]),
                        "oracle_selected_only": decode_messages(model, trace, selected),
                        "oracle_no_unrelated": decode_messages(model, trace, trace["native_message"] - unrelated)}
            for name, output in variants.items():
                arms[name].append(output["value_logits"])
                aggregates[name].append(output["aggregate_logits"])
            if outdir is not None and view == 0:
                # Small, fully observed examples for independently inspecting the decomposition.
                selected_trace = {k: v[:16].clone() for k, v in trace.items()}
                selected_trace.update(input_keys=batch.k[:16], input_values=batch.v[:16],
                                      query_tokens=batch.tokens[:16], contributors=batch.contributors[:16],
                                      answer_targets=batch.values[:16])
                torch.save(selected_trace, outdir / f"trace_{seed}_{panel}_{records}.pt")
    packed = {name: torch.stack(rows) for name, rows in result.items()}
    packed["family_ids"] = family_ids
    packed["arms"] = {name: torch.stack(rows) for name, rows in arms.items()}
    packed["aggregates"] = {name: torch.stack(rows) for name, rows in aggregates.items()}
    return packed


@torch.inference_mode()
def attention_panel(model, seed, panel, records, audit):
    logits, aggs, labels = [], [], []
    for view in range(5):
        batch = make_batch(seed, panel, records, view, audit)
        output = model(*batch.model_inputs())
        logits.append(output["values"])
        aggs.append(output["aggregate"])
        labels.append(batch.values)
    return torch.stack(logits), torch.stack(aggs), torch.stack(labels)


def repaired_logits(model, X, delta, alpha=1.0):
    weight = (model.read.weight.double() + alpha * delta[:, :-1]).float()
    bias = (model.read.bias.double() + alpha * delta[:, -1]).float()
    return F.linear(X[..., :-1].float(), weight, bias).reshape(*X.shape[:-1], 2, 8)


def original_path_logits(data, path):
    return data["native_logits" if path == "native" else "matrix_logits"]


def protection_receipt(model, X, delta, Q, indices, family_ids, matrix_only):
    basis, _, rank = protection_complement(Q, 33, rtol=RTOL)
    baseline = repaired_logits(model, X, torch.zeros_like(delta))
    after = repaired_logits(model, X, delta)
    out = {**rank, "anchor_family_ids": [family_ids[i] for i in indices],
           "anchor_indices": indices, "feature_path": "matrix_only" if matrix_only else "native",
           "fp64_delta_Q_max_abs": float((delta @ Q).abs().max()),
           "fp64_delta_orthonormal_Q_max_abs": float((delta @ basis).abs().max()) if basis.numel() else 0.,
           "fp32_anchor_logit_change_max_abs": float((after - baseline).abs().max()),
           "protects_path_baseline_not_all_native_requests": True}
    out["protection_pass"] = out["fp32_anchor_logit_change_max_abs"] <= TOL
    if not out["protection_pass"]:
        raise RuntimeError("deployed FP32 protection exceeded fixed tolerance")
    return out


@torch.inference_mode()
def fit_and_select(model, seed, fit, anchors, calibration, outdir):
    started = time.perf_counter()
    rows = []
    selections, updates, receipts = {}, {}, {}
    labels = fit["labels"].reshape(-1, 2)
    target = (4 * (F.one_hot(labels, 8).double() - 1 / 8)).reshape(-1, 16)
    for path in ("native", "matrix"):
        X = fit[f"X_{path}"].reshape(-1, 33)
        residual = target - original_path_logits(fit, path).reshape(-1, 16).double()
        base_correct = original_path_logits(anchors, path)[0].argmax(-1).eq(anchors["labels"][0]).all(-1)
        indices = base_correct.nonzero().flatten()[:16].tolist()
        if len(indices) != 16:
            raise RuntimeError("insufficient TRAIN anchors; no adaptive replacement allowed")
        Xa = anchors[f"X_{path}"][0]
        Q = Xa[indices].T
        for protected in (False, True):
            name = f"{path}_{'protected' if protected else 'o4'}"
            candidates = []
            for gamma in GAMMAS:
                delta, receipt = fit_delta(X, residual, Q if protected else None,
                                           ridge=len(X) * gamma, rtol=RTOL)
                for alpha in ALPHAS:
                    panels = {}
                    for n in (8, 16):
                        c = calibration[n]
                        logits = repaired_logits(model, c[f"X_{path}"], delta, alpha)
                        panels[str(n)] = score(logits, c["labels"])
                    row = {"seed": seed, "arm": name, "gamma": gamma, "alpha": alpha,
                           "calibration": panels, "fit_receipt": receipt}
                    rows.append(row)
                    rank = (sum(p["strict_complete"] for p in panels.values()),
                            sum(p["all_view_pairs"] for p in panels.values()), -alpha, gamma)
                    candidates.append((rank, row, alpha * delta))
            _, selected, delta = max(candidates, key=lambda item: item[0])
            selections[name] = selected
            updates[name] = delta
            receipts[name] = {"delta_sha256": tensor_digest(delta), "update_norm": float(delta.norm()),
                              "fit_rows": len(X), "fit_records": 8, "feature_path": path}
            if protected:
                receipts[name]["protection"] = protection_receipt(
                    model, Xa[indices], delta, Q, indices, anchors["family_ids"], path == "matrix")
            print(json.dumps({"phase": "selection", "seed": seed, "arm": name,
                              "gamma": selected["gamma"], "alpha": selected["alpha"],
                              "calibration8": selected["calibration"]["8"]["strict_complete"],
                              "calibration16": selected["calibration"]["16"]["strict_complete"]}), flush=True)
        name = f"{path}_full_protection"
        delta, receipt = fit_delta(X, residual, Xa.T, ridge=len(X) * .01, rtol=RTOL)
        updates[name] = delta
        receipts[name] = {"fit": receipt, "delta_sha256": tensor_digest(delta),
                          "protection": protection_receipt(model, Xa, delta, Xa.T,
                             list(range(len(Xa))), anchors["family_ids"], path == "matrix")}
    px = augmented(fit["source_payloads"].reshape(-1, 8))
    py = F.one_hot(fit["source_values"].reshape(-1), 8).double()
    probe, probe_receipt = fit_delta(px, py, ridge=len(px) * .001)
    packed = {"updates": updates, "probe": probe}
    target_path = outdir / f"repairs_seed{seed}.pt"
    torch.save(packed, target_path)
    result = {"seed": seed, "selections": selections, "update_receipts": receipts,
              "probe_receipt": probe_receipt, "closed_form_fit_seconds": time.perf_counter() - started,
              "repair_file": target_path.name, "repair_sha256": sha(target_path.read_bytes()),
              "optimizer_updates": 0, "backbone_updates": 0}
    save_json(outdir / f"CALIBRATION_seed{seed}.json", {"candidates": rows, "result": result})
    return packed, result


def probe_scores(data, probe):
    result = {}
    for name, feature in (("clean_payload_probe", data["clean"]), ("native_message_probe", data["messages"])):
        logits = (augmented(feature) @ probe.T)
        result[name] = score(logits, data["labels"], raw=True)
    return result


def panel_result(model, data, attention, packed):
    scores = {name: score(logits, data["labels"], data["aggregates"][name],
                          baseline=data["native_logits"], raw=True)
              for name, logits in data["arms"].items()}
    for name, delta in packed["updates"].items():
        path = "matrix" if name.startswith("matrix_") else "native"
        logits = repaired_logits(model, data[f"X_{path}"], delta)
        agg = data["matrix_aggregate" if path == "matrix" else "native_aggregate"]
        scores[name] = score(logits, data["labels"], agg, data["native_logits"], raw=True)
    alogits, aaggs, alabels = attention
    if not torch.equal(alabels, data["labels"]):
        raise RuntimeError("unpaired attention panel")
    scores["attention"] = score(alogits, alabels, aaggs, raw=True)
    scores.update(probe_scores(data, packed["probe"]))
    return {"family_ids": data["family_ids"], "targets": data["labels"].tolist(),
            "support_base_pairs": int(data["support_correct"][0].all(-1).sum()),
            "support_all_view_pairs": int(data["support_correct"].all(-1).sum()), "arms": scores}


def summarize_transfer(rows):
    keys = [k for k in rows[0] if k not in {"seed", "panel", "records", "view", "family_id", "role", "source_position", "answer_correct", "support_correct"}]
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["panel"], row["records"], "all")].append(row)
        grouped[(row["panel"], row["records"], "correct" if row["answer_correct"] else "wrong")].append(row)
    return [{"panel": panel, "records": records, "stratum": stratum,
             "role_rows": len(group), "support_correct": sum(r["support_correct"] for r in group),
             "metrics": {key: qstats([r[key] for r in group]) for key in keys}}
            for (panel, records, stratum), group in sorted(grouped.items())]


def source_manifest():
    return {p.name: sha(p.read_bytes()) for p in sorted(HERE.glob("*.py"))} | {
        "PROTOCOL.md": sha((HERE / "PROTOCOL.md").read_bytes())}


@torch.inference_mode()
def run(outdir):
    if outdir.exists() and any(outdir.iterdir()):
        raise RuntimeError("use a new empty output directory; evidence is append-only")
    outdir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    source = source_manifest()
    freeze = json.loads((HERE / "evidence" / "PROTOCOL_FREEZE.json").read_text())
    if source["PROTOCOL.md"] != freeze["sha256"]:
        raise RuntimeError("prospective protocol changed after freeze")
    save_json(outdir / "RUN_STARTED.json", {"utc": datetime.now(timezone.utc).isoformat(),
              "sources": source, "protocol_freeze": freeze, "python": sys.version,
              "torch": torch.__version__, "platform": platform.platform(),
              "cpu": platform.processor(), "threads": 1, "cuda_available": torch.cuda.is_available(),
              "protected_test_evaluation": False})
    started = time.perf_counter()
    store, manifest = read_verified_archive()
    audit = InputAudit()
    errors, transfer_rows, historical, selections, packed_seeds, identities = {}, [], {}, {}, {}, {}
    models = {}
    for seed in SEEDS:
        model, identity = load_model(store, manifest, seed)
        attention, ai = load_model(store, manifest, seed, "attention")
        models[seed] = (model, attention, weights_digest(model), weights_digest(attention))
        identities[str(seed)] = {"cog": identity, "attention": ai}
        historical[str(seed)] = {}
        for n in (8, 16):
            data = collect_cog(model, seed, "historical", n, audit, errors, transfer_rows, full=True, outdir=outdir)
            historical[str(seed)][str(n)] = {"support_base_pairs": int(data["support_correct"][0].all(-1).sum()),
                "arms": {name: score(logits, data["labels"], data["aggregates"][name], raw=True)
                         for name, logits in data["arms"].items()}}
        fit = collect_cog(model, seed, "fit", 8, audit, errors, transfer_rows)
        anchors = collect_cog(model, seed, "anchors", 8, audit, errors, transfer_rows)
        calibration = {n: collect_cog(model, seed, "calibration", n, audit, errors, transfer_rows) for n in (8, 16)}
        packed_seeds[seed], selections[str(seed)] = fit_and_select(model, seed, fit, anchors, calibration, outdir)
    # This is the temporal barrier: no validation/retention inputs have been generated.
    seal = {"utc": datetime.now(timezone.utc).isoformat(), "sources": source,
            "selections": selections, "original_checkpoints": identities,
            "all_three_seeds_selected_before_validation": True,
            "input_audit_at_selection": audit.receipt()}
    seal_path = outdir / "SELECTION_SEAL.json"
    save_json(seal_path, seal)
    seal_hash = sha(seal_path.read_bytes())
    print(json.dumps({"phase": "all_seeds_sealed", "sha256": seal_hash}), flush=True)
    save_json(outdir / "HISTORICAL_REPLAY.json", historical)
    expected = {8: 329, 16: 184}
    for n, count in expected.items():
        got = sum(historical[str(s)][str(n)]["arms"]["native"]["strict_complete"] for s in SEEDS)
        if got != count:
            raise RuntimeError(f"historical checkpoint replay mismatch at {n}: {got} vs {count}")
    validation = {}
    for seed in SEEDS:
        model, attention, before, abefore = models[seed]
        validation[str(seed)] = {}
        for panel in ("validation", "retention"):
            validation[str(seed)][panel] = {}
            for n in (8, 16):
                if sha(seal_path.read_bytes()) != seal_hash:
                    raise RuntimeError("selection seal altered during validation")
                data = collect_cog(model, seed, panel, n, audit, errors, transfer_rows, full=True,
                                   outdir=outdir if panel == "validation" else None)
                att = attention_panel(attention, seed, panel, n, audit)
                result = panel_result(model, data, att, packed_seeds[seed])
                validation[str(seed)][panel][str(n)] = result
                print(json.dumps({"phase": panel, "seed": seed, "records": n,
                    "strict": {arm: row["strict_complete"] for arm, row in result["arms"].items()}}), flush=True)
        if weights_digest(model) != before or weights_digest(attention) != abefore:
            raise RuntimeError("original trained weights were mutated")
    save_json(outdir / "OUTCOMES.json", validation)
    save_json(outdir / "INPUT_AUDIT.json", audit.receipt())
    save_json(outdir / "TRANSFER_SUMMARY.json", summarize_transfer(transfer_rows))
    with gzip.open(outdir / "TRANSFER_ROWS.csv.gz", "wt", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(transfer_rows[0]))
        writer.writeheader()
        writer.writerows(transfer_rows)
    save_json(outdir / "VERIFICATION.json", {"max_errors_and_counts": errors,
              "fixed_absolute_tolerance": TOL, "historical_strict_counts_matched": expected,
              "source_pins_after": assert_pins(PARENT), "original_model_tensors_unchanged": True,
              "all_sources_unchanged_during_run": source_manifest() == source,
              "selection_seal_sha256": seal_hash, "archive_sha256": manifest["archive"]["sha256"],
              "parts_verified": 27, "members_verified": 214, "checkpoints": identities,
              "optimizer_updates": 0, "backbone_updates": 0, "total_elapsed_seconds": time.perf_counter() - started,
              "closed_form_output_fits_are_parameter_updates": True,
              "protected_test_generated_or_evaluated": False})
    if source_manifest() != source:
        raise RuntimeError("implementation changed during execution")
    print(json.dumps({"finished": True, "seconds": time.perf_counter() - started,
                      "transfer_rows": len(transfer_rows), "out": str(outdir)}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.out.resolve())
