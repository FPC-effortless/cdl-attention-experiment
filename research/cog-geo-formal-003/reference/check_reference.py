"""Run executable algebra checks for the COG GEO FORMAL 003 reference."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from direct_memory import (  # noqa: E402
    BinaryRouteTree,
    Event,
    Memory,
    chunked_prefixes,
    direct_read,
    fixture_tree,
    normalized_payload,
    ordered_matrix_product,
    rotate3,
    serial_prefixes,
    step,
    tree_prefixes,
)


def close_memory(a: Memory, b: Memory, atol: float = 3e-12) -> bool:
    return all(np.allclose(x, y, rtol=3e-12, atol=atol) for x, y in zip(
        (a.P, a.C, a.Z, a.J), (b.P, b.C, b.Z, b.J)
    ))


def fixtures(n: int, slots: int, dv: int, F: int) -> list[Event]:
    events = []
    for t in range(n):
        v = np.array([np.sin((t + 1) * (j + 1) * 0.31) for j in range(dv)])
        phases = np.array([0.13 * (t + 1) * (f + 1) for f in range(F)])
        eta = 0.17 + 0.11 * (t % 6) if t % 7 != 3 else 0.0
        events.append(Event(address=(3 * t + 1) % slots, weight=eta,
                            theta_f=phases, value=v))
    return events


def check_work_efficient_scans() -> dict:
    rng = np.random.default_rng(441)
    S, dv, F, r = 5, 4, 3, 2
    W = rng.normal(size=(r, dv))
    initial = Memory.zeros(S, dv, F, r)
    initial.P[:] = rng.normal(size=initial.P.shape)
    initial.C[:] = rng.uniform(size=initial.C.shape)
    initial.Z[:] = rng.normal(size=initial.Z.shape) + 1j * rng.normal(size=initial.Z.shape)
    initial.J[:] = rng.normal(size=initial.J.shape) + 1j * rng.normal(size=initial.J.shape)
    lengths = [0, 1, 2, 3, 5, 8, 9, 17, 33]
    state_count = 0
    chunk_cases = 0
    for n in lengths:
        events = fixtures(n, S, dv, F)
        serial = serial_prefixes(initial, events, W)
        tree = tree_prefixes(initial, events, W)
        assert len(serial) == len(tree) == n + 1
        for a, b in zip(serial, tree):
            assert close_memory(a, b), f"tree/serial mismatch for n={n}"
            state_count += 1
        for k in [1, 2, 4, 7]:
            chunked = chunked_prefixes(initial, events, W, k)
            assert len(chunked) == n + 1
            for a, b in zip(serial, chunked):
                assert close_memory(a, b), f"chunk/serial mismatch n={n}, k={k}"
            chunk_cases += 1
    return {"lengths_including_empty_one_odd": lengths,
            "tree_prefix_states_compared": state_count,
            "chunk_sizes_checked": [1, 2, 4, 7],
            "length_chunk_cases": chunk_cases,
            "scan_work_claim": "Blelloch O(n) combines, O(log n) tree depth"}


def check_decision_tree_and_direct_read() -> dict:
    tree = fixture_tree()
    queries = [([1, 1], 0), ([1, -1], 1), ([-1, 1], 2), ([-1, -1], 3)]
    for h, address in queries:
        assert tree.route(np.asarray(h)) == address
    state = Memory.zeros(4, 2, 2, 1)
    W = np.array([[1.0, -1.0]])
    state = step(state, Event(1, 0.5, np.array([0.1, -0.2]), np.array([3.0, 4.0])), W)
    h = np.array([1.0, -1.0])
    record = direct_read(state, tree.route(h))
    assert record.C == 0.5 and np.array_equal(record.P, np.array([1.5, 2.0]))
    assert np.array_equal(record.Z, np.zeros(2)) is False
    empty = direct_read(state, 0)
    assert empty.C == 0 and np.array_equal(empty.P, np.zeros(2))
    return {"decision_tree_queries": len(queries), "one_record_gather_checked": True,
            "empty_slot_zero_feature_checked": True}


def check_causal_prefix_and_global_temporal_rotation() -> dict:
    S, dv, F, r = 4, 2, 3, 2
    W = np.array([[1.0, 0.5], [-0.25, 2.0]])
    initial = Memory.zeros(S, dv, F, r)
    initial.Z[:] = (np.arange(S * F).reshape(S, F) + 1) * (1 + 0.2j)
    initial.J[:] = (np.arange(S * F * r).reshape(S, F, r) + 1) * (0.1 + 0.3j)
    events = fixtures(9, S, dv, F)
    prefixes = tree_prefixes(initial, events, W)
    # Every causal prefix is also exactly the final state of execution truncated
    # at that point. Future events cannot mutate already returned snapshots.
    for t in range(len(events) + 1):
        truncated = serial_prefixes(initial, events[:t], W)[-1]
        assert close_memory(prefixes[t], truncated)
    frozen = prefixes[3].copy()
    _ = step(prefixes[-1], Event(0, 1.0, np.array([0.6, -0.1, 0.8]),
                                np.array([7.0, -2.0])), W)
    assert close_memory(prefixes[3], frozen)

    # A zero-write event leaves payload/occupancy of every slot unchanged but
    # rotates every temporal channel, including non-target slots.
    no_write = Event(2, 0.0, np.array([0.2, -0.4, 0.7]), np.array([9.0, 9.0]))
    out = step(initial, no_write, W)
    assert np.array_equal(out.P, initial.P) and np.array_equal(out.C, initial.C)
    phase = np.exp(1j * no_write.theta_f)
    assert np.allclose(out.Z, initial.Z * phase[None, :])
    assert np.allclose(out.J, initial.J * phase[None, :, None])
    assert not np.allclose(out.Z[0], initial.Z[0])
    return {"all_prefixes_match_truncated_execution": True,
            "future_does_not_mutate_prior_snapshot": True,
            "zero_write_preserves_all_payload_occupancy": True,
            "zero_write_rotates_temporal_channels_at_all_slots": True}


def check_exact_binding_collision() -> dict:
    # Two reassociations with identical P,C,Z and different J. Values and
    # weights instantiate the specified collision: A=(.5,0),(0,.75),
    # B=(0,.5),(.75,0), with w=(.5,.25), theta_1=0, theta_2=theta.
    S, dv, F, r = 1, 2, 1, 2
    W = np.array([[1.0, 2.0], [-0.5, 0.25]])
    A = [np.array([0.5, 0.0]), np.array([0.0, 0.75])]
    B = [np.array([0.0, 0.5]), np.array([0.75, 0.0])]
    weights = [0.5, 0.25]
    theta = 0.83

    def history(values, final_theta):
        state = Memory.zeros(S, dv, F, r)
        for i, v in enumerate(values):
            phase = 0.0 if i == 0 else final_theta
            state = step(state, Event(0, weights[i], np.array([phase]), v), W)
        return state

    sa = history(A, theta)
    sb = history(B, theta)
    assert np.allclose(sa.P, sb.P)
    assert np.allclose(sa.C, sb.C)
    assert np.allclose(sa.Z, sb.Z)
    expected = 0.1875 * (np.exp(1j * theta) - 1.0) * (W @ np.array([1.0, -1.0]))
    assert np.allclose(sa.J[0, 0] - sb.J[0, 0], expected)
    assert np.linalg.norm(expected) > 0

    da, db = history(A, 0.0), history(B, 0.0)
    assert np.allclose(da.P, db.P) and np.allclose(da.C, db.C) and np.allclose(da.Z, db.Z)
    assert np.allclose(da.J, db.J)
    return {"marginals_P_C_Z_equal_for_nonzero_phase": True,
            "joint_difference_matches_formula": True,
            "theta_zero_degeneracy_checked": True,
            "expected_J_difference_norm": float(np.linalg.norm(expected))}


def check_overwrite_normalization_and_projection_kernel() -> dict:
    S, dv, F, r = 2, 3, 2, 2
    W = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    state = Memory.zeros(S, dv, F, r)
    theta = np.array([0.1, 0.2])
    e1 = Event(0, 0.5, theta, np.array([2.0, 4.0, 8.0]))
    e2 = Event(0, 0.25, -theta, np.array([6.0, 0.0, -2.0]))
    state = step(step(state, e1, W), e2, W)
    expected_c = 1.0 - (1.0 - 0.5) * (1.0 - 0.25)
    expected_p = 0.75 * 0.5 * e1.value + 0.25 * e2.value
    assert np.isclose(state.C[0], expected_c)
    assert np.allclose(state.P[0], expected_p)
    assert np.allclose(normalized_payload(state, 0), expected_p / expected_c)
    assert np.array_equal(normalized_payload(Memory.zeros(S, dv, F, r), 0), np.zeros(dv))
    assert np.all((state.C >= 0) & (state.C <= 1))

    # w=1 fully overwrites payload/occupancy and erases old temporal state at
    # the addressed slot while still rotating other slots.
    overwrite = Event(0, 1.0, np.array([0.0, 0.8]), np.array([-3.0, 5.0, 7.0]))
    out = step(state, overwrite, W)
    assert np.array_equal(out.P[0], overwrite.value) and out.C[0] == 1.0
    assert np.allclose(out.Z[0], np.ones(F))
    assert np.allclose(out.J[0], np.broadcast_to((W @ overwrite.value), (F, r)))
    assert np.allclose(out.Z[1], state.Z[1] * np.exp(1j * overwrite.theta_f))

    # W has rank 2 in R^3; e3 lies in its kernel, so J receives zero payload.
    kernel = step(Memory.zeros(S, dv, F, r), Event(
        1, 1.0, np.zeros(F), np.array([0.0, 0.0, 1.0])), W)
    assert np.linalg.matrix_rank(W) == 2 and np.array_equal(W @ np.array([0., 0., 1.]), np.zeros(r))
    assert np.array_equal(kernel.J[1], np.zeros((F, r), dtype=complex))
    return {"normalized_payload_checked": True, "empty_normalization_zero_checked": True,
            "full_payload_overwrite_checked": True, "projection_rank": 2,
            "projection_kernel_write_checked": True}


def check_fixed_block_rotations() -> dict:
    rx, rz = rotate3(0, np.pi / 3), rotate3(2, np.pi / 4)
    v = np.array([0.4, -1.2, 2.3])
    ordered = ordered_matrix_product([rx, rz])
    reverse = ordered_matrix_product([rz, rx])
    assert np.allclose(ordered @ v, rz @ (rx @ v))
    assert not np.allclose(ordered, reverse)
    assert np.isclose(np.linalg.norm(ordered @ v), np.linalg.norm(v))
    assert np.allclose(ordered.T @ ordered, np.eye(3), atol=1e-12)
    ry = rotate3(1, -0.29)
    assert np.allclose((rz @ rx) @ ry, rz @ (rx @ ry), atol=1e-12)
    return {"noncommuting_order_checked": True, "norm_and_orthogonality_checked": True,
            "ordered_associativity_checked": True}


def main() -> None:
    checks = {
        "scans": check_work_efficient_scans(),
        "direct_route_and_gather": check_decision_tree_and_direct_read(),
        "causal_prefix_global_rotation": check_causal_prefix_and_global_temporal_rotation(),
        "binding_collision": check_exact_binding_collision(),
        "overwrite_normalization_projection": check_overwrite_normalization_and_projection_kernel(),
        "fixed_block_rotations": check_fixed_block_rotations(),
    }
    print(json.dumps({
        "spec": "COG GEO FORMAL 003; algebra demonstrator, not learned-model evaluation",
        "route_and_coefficients": "precomputed fixtures; no attention or slot scoring",
        "checks": checks,
        "throughput_claim": None,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
