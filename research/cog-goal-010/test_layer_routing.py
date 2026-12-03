"""Checkpoint and causal-route checks for the native layer-address candidate.

Run from the study workspace with python -m cog_goal_010.test_layer_routing.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from cog_agent_memory_006.environment import generate_teacher
from cog_agent_memory_006.models import EventCOG, parameter_count, state_bytes
from cog_agent_memory_006.observations import FEATURE_DIM, HEAD_SIZES
from cog_goal_010.layer_routing import RoutedEventCOG

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "cog_agent_memory_006/remote_output/cog-agent-memory-006/fits/cog/complete.pt"
CHECKSUM = "28225f51c38006c03db555a4645c0879106b89a1f5626fef92da94e4a5f0c273"
HERE = Path(__file__).resolve().parent


def pairs(outputs):
    heads, state = outputs
    return [*heads.values(), *(tensor for layer in state for tensor in layer)]


def errors(first, second):
    return max((one - two).abs().max().item() for one, two in zip(pairs(first), pairs(second), strict=True))


def same_choices(first, second):
    return all(torch.equal(x.argmax(-1), second[0][name].argmax(-1)) for name, x in first[0].items())


def stream(model, sequence):
    state = None
    pieces = {name: [] for name in HEAD_SIZES}
    for chunk in sequence.split([1, 30, 2, 31, sequence.shape[1] - 64], dim=1):
        heads, state = model(chunk, state)
        for name, scores in heads.items():
            pieces[name].append(scores)
    return {name: torch.cat(parts, dim=1) for name, parts in pieces.items()}, state


def capture_route(module, inputs, *, captures, index):
    captures[index] = inputs[1]


def history_check(model, histories, queries):
    """Replay the same probe after each history, with no write shared across probes."""
    from functools import partial

    _, state = model(histories)
    num_histories, num_queries = len(histories), len(queries)
    role_inputs = queries.repeat(num_histories, 1, 1)
    expanded = [
        tuple(tensor.repeat_interleave(num_queries, 0) for tensor in layer)
        for layer in state
    ]
    captures = {}
    handles = [
        block.register_forward_pre_hook(partial(capture_route, captures=captures, index=index))
        for index, block in enumerate(model.blocks)
    ]
    try:
        model(role_inputs, expanded)
    finally:
        for handle in handles:
            handle.remove()
    role0, address0, payload0 = captures[0]
    role1, address1, payload1 = captures[1]
    assert torch.equal(role0, role1) and torch.equal(payload0, payload1)
    first = address0.reshape(num_histories, num_queries, 8)
    second = address1.reshape(num_histories, num_queries, 8)
    assert torch.equal(first, first[:1].expand_as(first))
    roles = role1.argmax(-1).reshape(num_histories, num_queries)
    assert torch.equal(roles, roles[:1].expand_as(roles))
    selected = second.argmax(-1)
    changed = (selected != selected[:1]).any(0)
    direct = roles[0] != 0
    direct_read = roles[0] == 2
    span = (second.amax(0) - second.amin(0)).amax().item()
    return dict(
        histories=num_histories,
        probes=num_queries,
        max_logit_range_over_histories=span,
        hard_address_changed_probes=int(changed.sum()),
        nonbackground_probes=int(direct.sum()),
        nonbackground_changed_probes=int((direct & changed).sum()),
        direct_read_probes=int(direct_read.sum()),
        direct_read_changed_probes=int((direct_read & changed).sum()),
        history_independent_first_layer_address=True,
        role_and_payload_unchanged=True,
    )


def gradient_check(model, x):
    model.train()
    logits, state = model(x)
    loss = sum(scores.square().mean() for scores in logits.values())
    loss.backward()
    grads = dict(
        tied_address_weights=model.roles.weight.grad[4:12].norm().item(),
        block_one_input_projection=model.blocks[0].inp.weight.grad.norm().item(),
        block_two_output_projection=model.blocks[1].out.weight.grad.norm().item(),
    )
    assert all(np.isfinite(x) and x > 0 for x in grads.values())
    model.zero_grad(set_to_none=True)
    model.eval()
    return grads


def route_history_gradient(model, features, previous):
    captures = []
    handle = model.blocks[1].register_forward_pre_hook(lambda module, inputs: captures.append(inputs[1][1]))
    short = previous[0][0].detach().requires_grad_()
    state = [(short, previous[0][1]), previous[1]]
    try:
        model(features, state)
    finally:
        handle.remove()
    cotangent = torch.arange(1, 9, dtype=short.dtype, device=short.device)
    gradient, = torch.autograd.grad((captures[0] * cotangent).sum(), short, allow_unused=True)
    return 0.0 if gradient is None else gradient.norm().item()


def main(output):
    torch.set_num_threads(1)
    torch.manual_seed(610300)
    assert hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest() == CHECKSUM
    ck = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    original = EventCOG(FEATURE_DIM, HEAD_SIZES).eval()
    shared = RoutedEventCOG(FEATURE_DIM, HEAD_SIZES, routing="shared").eval()
    candidate = RoutedEventCOG(FEATURE_DIM, HEAD_SIZES, routing="layer_address").eval()
    models = (original, shared, candidate)
    for model in models:
        model.load_state_dict(ck["model"], strict=True)
        assert parameter_count(model) == 132028
        assert list(model.state_dict()) == list(original.state_dict())

    history_seeds = list(range(610300, 610316))
    episode = lambda seed: torch.from_numpy(generate_teacher(seed, delay=0, family=3)[0])
    histories = torch.stack([episode(seed)[:64] for seed in history_seeds])
    probes = episode(610316)[:192, None]
    features = torch.stack([episode(seed)[:129] for seed in history_seeds[:3]])
    precision = {}
    history = {}
    for dtype, tol in [(torch.float32, 6e-5), (torch.float64, 1e-11)]:
        for model in models:
            model.to(dtype=dtype)
        with torch.no_grad():
            x = features.to(dtype)
            baseline = original(x)
            copy = shared(x)
            _, initial = original(x[:, :64])
            assert all(torch.equal(a, b) for a, b in zip(pairs(baseline), pairs(copy), strict=True))
            carried_original = original(x[:, 64:], initial)
            carried_shared = shared(x[:, 64:], initial)
            assert errors(carried_original, carried_shared) == 0
            full = candidate(x)
            split = stream(candidate, x)
            diff = errors(full, split)
            assert diff <= tol and same_choices(full, split), (dtype, diff)
            assert [t.shape for layer in full[1] for t in layer] == [t.shape for layer in baseline[1] for t in layer]
            precision[str(dtype)] = {
                "shared_parity_max_abs_difference": errors(baseline, copy),
                "shared_carried_parity_max_abs_difference": errors(carried_original, carried_shared),
                "candidate_streaming_max_abs_difference": diff,
                "streaming_head_argmax_all_equal": True,
                "candidate_vs_shared_max_abs_difference": errors(baseline, full),
                "logical_state_bytes_per_stream": state_bytes(full[1]) // len(x),
            }
            if dtype == torch.float32:
                for model in (shared, candidate):
                    history[model.routing] = history_check(model, histories, probes)
                assert history["shared"]["max_logit_range_over_histories"] == 0
                assert history["layer_address"]["max_logit_range_over_histories"] > 0
    gradients = gradient_check(candidate, x[:, :33])
    short_gradients = {model.routing: route_history_gradient(model, x[:, 64:65], initial) for model in (shared, candidate)}
    assert short_gradients["shared"] == 0 and short_gradients["layer_address"] > 0
    results = dict(
        checkpoint_sha256=CHECKSUM, pytorch=torch.__version__, python=sys.version.split()[0],
        nominal_trainable_parameters=132028, extra_trainable_parameters=0,
        extra_linear_multiply_accumulates_per_event=64 * 8,
        full_sequence_shape=list(features.shape), torch_threads=torch.get_num_threads(),
        history_seeds=history_seeds, probe_seed=610316, history_prefix_length=64,
        history_probe_protocol="Each of the first 192 public observations is independently replayed after each 64-event teacher history. These are counterfactual single-event probes.",
        precision=precision, history_dependence=history, loss_gradient_norms=gradients,
        second_layer_address_logit_vjp_to_previous_first_layer_short_state=short_gradients,
        optimizer_updates=0,
    )
    output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=HERE / "LAYER_ROUTING_CHECKS.json")
    main(parser.parse_args().output)
