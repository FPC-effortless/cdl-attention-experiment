"""Frozen-controller response to exhaustive reordering of the four current choices."""
import collections
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "cog_agent_memory_006"))
from environment import TrackB1Env
from models import build_model, state_map
from observations import ACTIONS, FEATURE_DIM, FEATURE_LAYOUT, HEAD_SIZES

FEATURES = {}
offset = 0
for name, width in FEATURE_LAYOUT:
    FEATURES[name] = slice(offset, offset + width)
    offset += width
SCOPES = tuple(range(4))
ORDERS = list(itertools.permutations(SCOPES))
N_PER_SCOPE = 8
SEED_START = 610300000
MODEL_HASHES = {
    "cog_original": "28225f51c38006c03db555a4645c0879106b89a1f5626fef92da94e4a5f0c273",
    "gru_original": "5a17218114e415ce981b1777348bfbb0cc1ee7b1f886ad43a1fc97a3661e36e6",
    "cog_balanced": "173a4a6719014b2aabe0c4f9d53c1776bf90ba57ca895144e0cb1f1299a90193",
    "gru_balanced": "89c60fdab2e8026c6e6bc4fe0305538a68b690797cbdc67efd5f01ffbb6bcd3e",
}


def checksum(data):
    return hashlib.sha256(data).hexdigest()


def public_receipt_scope(prefix):
    """Use the most recent successful receipt for the public policy field."""
    for obs in reversed(prefix):
        receipt = obs[FEATURES["read_receipt"]]
        if receipt[0] and receipt[1] and receipt[2]:
            return int(round(16 * float(receipt[16])))
    raise AssertionError("eligible decision must have a delivered policy receipt")


def collect_histories():
    counts = collections.Counter()
    histories = []
    for seed in itertools.count(SEED_START):
        env = TrackB1Env(seed=seed, delay=0, family=3)
        if counts[env.scope] == N_PER_SCOPE:
            continue
        prefix = []
        while not env.done:
            obs = env.observe()
            target = env.expert_targets()
            if env.phase == "action" and env.job is not None and target["action"] == ACTIONS.index("start"):
                assert env.policy_version == 1
                scope = public_receipt_scope(prefix)
                assert scope == env.scope
                current = obs[FEATURES["payload_candidates"]].reshape(4, 4)
                order = tuple(int(round(float(v) * 16)) for v in current[:, 0])
                assert sorted(order) == list(SCOPES) and not current[:, 1:].any()
                assert order[target["payload"]] == scope
                variants = []
                previous_payloads = env.payloads
                for ordering in ORDERS:
                    env.payloads = [(v, 0, 0, 0) for v in ordering]
                    variant = env.observe()
                    same = variant.copy()
                    same[FEATURES["payload_candidates"]] = obs[FEATURES["payload_candidates"]]
                    assert np.array_equal(same, obs)
                    assert ordering[env.expert_targets()["payload"]] == scope
                    variants.append(variant)
                env.payloads = previous_payloads
                assert np.array_equal(variants[ORDERS.index(order)], env.observe())
                histories.append((seed, scope, np.stack(prefix), np.stack(variants), order))
                counts[scope] += 1
                break
            prefix.append(obs)
            env.step({key: max(0, value) for key, value in target.items()})
        if len(histories) == len(SCOPES) * N_PER_SCOPE:
            return histories


def load_model(name):
    arm, regime = name.split("_")
    study = "006" if regime == "original" else "008"
    arm_dir = arm if regime == "original" else name
    path = ROOT / f"cog_agent_memory_{study}/remote_output/cog-agent-memory-{study}/fits/{arm_dir}/complete.pt"
    assert checksum(path.read_bytes()) == MODEL_HASHES[name]
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(arm, FEATURE_DIM, HEAD_SIZES, seed=60601, ff_width=256)
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.eval(), arm


@torch.inference_mode()
def predict(name, histories):
    model, arm = load_model(name)
    collected = []
    for seed, scope, prefix, variants, orig in histories:
        _, state = model(torch.from_numpy(prefix[None]))
        axis = 1 if arm == "gru" else 0
        repeated = state_map(state, lambda tensor: torch.repeat_interleave(tensor, len(ORDERS), dim=axis))
        original_index = ORDERS.index(orig)
        reference, _ = model(torch.from_numpy(variants[original_index][None, None]), state)
        outputs, _ = model(torch.from_numpy(variants[:, None]), repeated)
        error = 0.0
        for key in reference:
            error = max(error, (reference[key][0] - outputs[key][original_index]).abs().max().item())
            assert torch.allclose(reference[key][0], outputs[key][original_index], atol=4e-5, rtol=1e-5)
            assert reference[key].argmax(-1).item() == outputs[key][original_index].argmax(-1).item()
        choices = outputs["payload"][:, 0, :].argmax(-1).tolist()
        actions = outputs["action"][:, 0, :].argmax(-1).tolist()
        collected.append(dict(seed=seed, actual_scope=scope, order_index=original_index, original_order=list(orig),
                              payload_logits=outputs["payload"][:, 0, :].tolist(),
                              prefix_length=len(prefix), prefix_sha256=checksum(prefix.tobytes()),
                              action_input_sha256=checksum(variants.tobytes()), choices=choices,
                              actions=actions, original_max_abs_logit_error=error))
    return collected


def summarize(rows):
    totals = collections.Counter()
    slot_hist = np.zeros(4, dtype=int)
    per_scope = np.zeros(4, dtype=int)
    consistency_pairs = 0
    details = []
    for row in rows:
        pred = row["choices"]
        scope = row["actual_scope"]
        original = row["order_index"]
        semantic = [order[index] for order, index in zip(ORDERS, pred, strict=True)]
        correct = semantic.count(scope)
        counts = collections.Counter(semantic)
        agreement = sum(n * (n - 1) // 2 for n in counts.values())
        consistency_pairs += agreement
        per_scope[scope] += correct
        slot_hist += np.bincount(pred, minlength=4)
        totals.update(dict(correct=correct, history_count=len(pred), order_invariant_index=int(len(set(pred)) == 1),
                           order_invariant_value=int(len(counts) == 1), all_orders_correct=int(correct==24),
                           original_position_agreement=pred.count(pred[original]),
                           original_value_agreement=semantic.count(semantic[original])))
        if "actions" in row:
            start = ACTIONS.index("start")
            totals["eligible_start_predicted"] += row["actions"].count(start)
            totals["joint_start_and_scope_correct"] += sum(a == start and v == scope for a, v in zip(row["actions"], semantic))
        details.append(dict(seed=row["seed"], correct_orders=correct, distinct_positions=len(set(pred)),
                            modal_position_count=max(collections.Counter(pred).values()),
                            distinct_selected_values=len(counts), semantic_agreeing_pairs=agreement))
    return dict(totals=totals, position_histogram=slot_hist.tolist(), correct_by_scope=per_scope.tolist(),
                semantic_agreeing_pairs=consistency_pairs, semantic_total_pairs=276 * len(rows), per_history=details)


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    histories = collect_histories()
    predictions = {name: predict(name, histories) for name in MODEL_HASHES}
    controls = {}
    for name in ("receipt_match", "fixed_index_3"):
        controls[name] = []
        for seed, scope, prefix, variants, order in histories:
            assert variants.shape == (24, FEATURE_DIM)
            retrieved = public_receipt_scope(prefix)
            choices = [list((variant[FEATURES["payload_candidates"]].reshape(4,4)[:,0]*16).astype(int)).index(retrieved)
                       for variant in variants] if name == "receipt_match" else [3] * 24
            controls[name].append(dict(seed=seed, actual_scope=scope, order_index=ORDERS.index(order), choices=choices))
    summaries = {name:summarize(rows) for name, rows in {**predictions, **controls}.items()}
    assert summaries["receipt_match"]["totals"]["correct"] == 768
    assert summaries["fixed_index_3"]["totals"]["correct"] == 192
    data=dict(protocol="first eligible start, family 3, delay 0, teacher prefix", seed_start=SEED_START,
              instances_per_scope=N_PER_SCOPE, orders=ORDERS, checkpoints=MODEL_HASHES, torch_version=torch.__version__,
              numpy_version=np.__version__, seeds=[h[0] for h in histories], controls=controls,
              predictions=predictions, summaries=summaries, script_sha256=checksum(Path(__file__).read_bytes()))
    (HERE / "results.json").write_text(json.dumps(data,indent=2)+"\n")
    for name, s in summaries.items():
        print(name, json.dumps(s["totals"]), s["position_histogram"])

if __name__ == "__main__":
    main()
