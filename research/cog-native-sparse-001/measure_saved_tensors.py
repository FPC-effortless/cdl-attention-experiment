#!/usr/bin/env python3
"""Measure saved-for-backward tensor storage for the recovered COG FFN.

The metric is unique backing-storage bytes referenced by tensors saved through
torch.autograd.graph.saved_tensors_hooks at the end of the FFN forward pass.
Original Parameter and input storages are excluded by storage identity. This
includes saved layout copies of weights and routing tensors, not just hidden
activations. It is NOT whole-process peak memory, allocator-reserved memory,
inference memory, or total model training memory. Autograd bookkeeping, unsaved
outputs and transient workspaces are outside this metric.

Parameter gradient bytes are measured after a backward pass, without an
optimizer update. AdamW two-moment byte counts are analytical FP32 estimates;
no optimizer or moment tensors are instantiated here.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F

from checkpoint_adapter import DEFAULT_CHECKPOINT, load_reference
from grouped_ffn import GroupedCogFFN


ROOT = Path(__file__).resolve().parent


def storage_key(tensor: Tensor):
    storage = tensor.untyped_storage()
    return (tensor.device.type, tensor.device.index, storage.data_ptr(), storage.nbytes())


def tensor_bytes(tensor: Tensor) -> int:
    return tensor.numel() * tensor.element_size()


def unique_storage_bytes(tensors) -> int:
    return sum({storage_key(t): t.untyped_storage().nbytes() for t in tensors}.values())


def measure(module, x: Tensor, name: str):
    module.train()
    module.zero_grad(set_to_none=True)
    excluded = {storage_key(p): "parameter" for p in module.parameters()}
    excluded[storage_key(x)] = "input"
    retained = {}
    excluded_calls = {"parameter": 0, "input": 0}
    pack_calls = 0

    def pack(tensor: Tensor):
        nonlocal pack_calls
        pack_calls += 1
        key = storage_key(tensor)
        if key in excluded:
            excluded_calls[excluded[key]] += 1
        else:
            entry = retained.setdefault(key, {
                "storage_index": len(retained),
                "backing_storage_bytes": tensor.untyped_storage().nbytes(),
                "dtype": str(tensor.dtype),
                "saved_reference_count": 0,
                "views": [],
            })
            entry["saved_reference_count"] += 1
            view = {"shape": list(tensor.shape), "stride": list(tensor.stride()),
                    "storage_offset": tensor.storage_offset(),
                    "logical_tensor_bytes": tensor_bytes(tensor)}
            if view not in entry["views"]:
                entry["views"].append(view)
        # Return a detached alias, so the saved object holds the same storage
        # without storing a reference to this tensor's forward autograd graph.
        return tensor.detach()

    def unpack(saved):
        return saved

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        y = module(x)
    # Snapshot the recorded saved storages before constructing the backward
    # seed or running backward. Metadata alone is retained in this dictionary.
    forward_storages = list(retained.values())
    saved_bytes = sum(s["backing_storage_bytes"] for s in forward_storages)
    by_dtype = {}
    for storage in forward_storages:
        by_dtype[storage["dtype"]] = by_dtype.get(storage["dtype"], 0) + storage["backing_storage_bytes"]
    assert torch.isfinite(y).all()
    y.backward(torch.ones_like(y))
    parameters = list(module.parameters())
    gradients = [p.grad for p in parameters if p.grad is not None]
    assert all(torch.isfinite(g).all() for g in gradients)
    parameter_bytes = sum(tensor_bytes(p) for p in parameters)
    gradient_bytes = sum(tensor_bytes(g) for g in gradients)
    record = {
        "variant": name,
        "tokens": x.shape[-2],
        "input_shape": list(x.shape),
        "dtype": str(x.dtype),
        "device": str(x.device),
        "training": module.training,
        "retained_saved_tensor_storage_bytes_excluding_parameter_and_input_storages": saved_bytes,
        "saved_storage_bytes_by_dtype": by_dtype,
        "saved_unique_storage_count": len(forward_storages),
        "saved_tensor_hook_calls": pack_calls,
        "excluded_saved_hook_calls": excluded_calls,
        "parameter_elements": sum(p.numel() for p in parameters),
        "parameter_logical_bytes": parameter_bytes,
        "parameter_unique_storage_bytes": unique_storage_bytes(parameters),
        "allocated_parameter_gradient_logical_bytes_after_backward": gradient_bytes,
        "allocated_parameter_gradient_unique_storage_bytes_after_backward": unique_storage_bytes(gradients),
        "parameters_without_gradient": [n for n, p in module.named_parameters() if p.grad is None],
        "analytical_adamw_two_moment_bytes_if_all_parameters_initialized": 2 * parameter_bytes,
        "analytical_adamw_two_moment_bytes_for_parameters_with_gradient": 2 * gradient_bytes,
        "adamw_state_instantiated": False,
        "excluded_input_storage_bytes": x.untyped_storage().nbytes(),
        "excluded_input_gradient_bytes_after_backward": tensor_bytes(x.grad) if x.grad is not None else 0,
        "unsaved_output_logical_bytes": tensor_bytes(y),
        "saved_storage_details": forward_storages,
    }
    if isinstance(module, GroupedCogFFN) and module.mode == "routed":
        with torch.no_grad():
            routes = module.route_details(x.detach())
            counts = torch.bincount(routes["indices"].reshape(-1), minlength=module.groups)
        record["selected_token_counts_by_group"] = counts.tolist()
        record["selected_groups_per_token"] = module.active_groups
    module.zero_grad(set_to_none=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=ROOT / "memory_accounting.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model, receipt = load_reference(args.checkpoint)
    original = model.core.blocks[0].ff
    assert original[0].in_features == original[2].out_features == 64
    assert original[0].out_features == original[2].in_features == 1690
    assert all(p.dtype == torch.float32 and p.device.type == "cpu" for p in original.parameters())
    cases = []
    for tokens in (128, 1024):
        generator = torch.Generator(device="cpu").manual_seed(51040 + tokens)
        # The original FFN receives a normalized residual vector. This matched
        # synthetic input has LayerNorm-like scale but is not a model-quality set.
        base = F.layer_norm(torch.randn((1, tokens, 64), generator=generator), (64,))
        specs = (("original", None, 2), ("dense", "dense", 2),
                 ("all_groups", "all_groups", 2),
                 ("routed2", "routed", 2), ("routed5", "routed", 5))
        for name, mode, active in specs:
            module = (copy.deepcopy(original) if mode is None else
                      GroupedCogFFN.from_sequential(original, groups=10, mode=mode,
                                                    active_groups=active, router_seed=40040))
            x = base.detach().clone().requires_grad_(True)
            cases.append(measure(module, x, name))
        baseline = cases[-5]["retained_saved_tensor_storage_bytes_excluding_parameter_and_input_storages"]
        for case in cases[-5:]:
            current = case["retained_saved_tensor_storage_bytes_excluding_parameter_and_input_storages"]
            case["saved_storage_ratio_to_original_at_same_tokens"] = current / baseline
            case["saved_storage_reduction_fraction_vs_original"] = 1 - current / baseline

    result = {
        "status": "completed",
        "scope": "recovered checkpoint block-0 FFN only, CPU FP32 training-mode forward and backward",
        "measurement": "unique tensor backing storage retained by autograd saves at end of FFN forward; excludes parameter and input storages",
        "not_measured": ["whole-process peak or RSS", "allocator reserved bytes", "transient workspaces",
                         "autograd non-tensor bookkeeping", "inference memory", "whole-model training memory"],
        "checkpoint_receipt": receipt,
        "torch_version": torch.__version__,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "module_sha256": hashlib.sha256((ROOT / "grouped_ffn.py").read_bytes()).hexdigest(),
        "input_note": "matched synthetic LayerNorm-scaled inputs; does not evaluate model quality or learned routing",
        "optimizer_note": "AdamW counts include only two FP32 moment tensors, exclude step scalars/master weights, and were not allocated",
        "cases": cases,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps([{
        "tokens": c["tokens"], "variant": c["variant"],
        "saved_bytes": c["retained_saved_tensor_storage_bytes_excluding_parameter_and_input_storages"],
        "ratio": c["saved_storage_ratio_to_original_at_same_tokens"],
        "parameter_bytes": c["parameter_logical_bytes"],
        "gradient_bytes": c["allocated_parameter_gradient_logical_bytes_after_backward"],
    } for c in cases], indent=2))


if __name__ == "__main__":
    main()
