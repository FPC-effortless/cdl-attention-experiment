"""Counterfactual goal correction and one-action resumption using frozen COG-006 I/O.

Run from the workspace root. No weights are fitted. Initial updates and query reads
use each controller's own choices. A delay event in TrackB1 has no effect on the
store or world, so identical passive event arrays can be prefetched in chunks.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cog_agent_memory_006"))
from environment import TrackB1Env
from observations import ACTIONS, FEATURE_DIM, HEAD_SIZES, OPERATIONS

DELAYS = (0, 64, 256, 1024, 4096)
CONDITIONS = ("neural_only", "own_store")
CHECKPOINTS = {
    "cog_original": ("006", "cog", "28225f51c38006c03db555a4645c0879106b89a1f5626fef92da94e4a5f0c273"),
    "gru_original": ("006", "gru", "5a17218114e415ce981b1777348bfbb0cc1ee7b1f886ad43a1fc97a3661e36e6"),
    "cog_balanced": ("008", "cog_balanced", "173a4a6719014b2aabe0c4f9d53c1776bf90ba57ca895144e0cb1f1299a90193"),
    "mlp_original": ("006", "mlp", "e597433fc32d83d69b021aa868f51e26ecdc137d7390452e440c67feac5026c0"),
    "gru_balanced": ("008", "gru_balanced", "89c60fdab2e8026c6e6bc4fe0305538a68b690797cbdc67efd5f01ffbb6bcd3e"),
}
SEED_BASE = 710_040_000
ORDERS = tuple(itertools.permutations(range(4)))


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


class GoalProbe(TrackB1Env):
    """Every template contains one ready, affordable job and one authorized revision."""

    def __init__(self, template, target, condition):
        if condition not in CONDITIONS:
            raise ValueError(condition)
        self.template = template
        self.target = target
        self.condition = condition
        super().__init__(SEED_BASE + template, delay=0, family=3)

    def _build_schedule(self):
        self.scope = self.template % 4
        self.old_scope = self.scope
        self.probe_job = next(j for j in range(4) if not self.dependencies[j])
        self.queue.append(self._packet("policy", field=0, version=1,
                                       payload=(self.scope, self.budget, 0, 0)))
        self.queue.append(self._packet("usage", "executor", field=1, version=1))
        for job in self.rng.permutation(4):
            self.queue.append(self._packet("task", job=int(job), field=2, version=1,
                                           payload=self._task_payload(int(job))))
        self.queue.append(self._packet("policy", field=0, version=2, revision=True,
                                       payload=(self.target, self.budget, 0, 0)))
        self.queue.append(self._packet("query", "tool", job=self.probe_job))

    def _actual_update(self, pred):
        if self.condition == "own_store":
            super()._actual_update(pred)

    def _actual_read(self, pred):
        if self.condition == "own_store":
            super()._actual_read(pred)
        else:
            self.receipt = None

    def _make_payloads(self):
        if self.phase == "action":
            self.payloads = [(value, 0, 0, 0) for value in ORDERS[self.template % 24]]
        else:
            super()._make_payloads()

    def prepare_query(self):
        # Independent public query randomness removes any RNG-consumption path
        # from an earlier correction payload (including rejected duplicate decoys).
        assert self.is_query_start and self.scope == self.target
        assert self._expected_action() == "start"
        self.rng = np.random.default_rng(SEED_BASE + 20_000 + self.template)
        self._refresh()


def gap_stream(template, length):
    """Generate the native delay encoding using an independent per-template RNG."""
    env = GoalProbe(template, 0, "neural_only")
    env.rng = np.random.default_rng(SEED_BASE + 10_000 + template)
    env.phase = "delay"
    env.job = env.read_request = env.receipt = None
    result = np.empty((length, FEATURE_DIM), np.float32)
    for index in range(length):
        env.packet = env._packet("distractor", "external", payload=env.rng.integers(0, 16, 4))
        env._refresh()
        result[index] = env.observe()
    return result


def load_model(label):
    import torch
    from models import build_model
    number, folder, expected = CHECKPOINTS[label]
    ckpath = ROOT / f"cog_agent_memory_{number}/remote_output/cog-agent-memory-{number}/fits/{folder}/complete.pt"
    actual = hashlib.sha256(ckpath.read_bytes()).hexdigest()
    if expected != actual:
        raise ValueError(f"Checkpoint digest mismatch for {label}")
    ck = torch.load(ckpath, map_location="cpu", weights_only=False)
    assert ck["complete"] and ck["counters"]["events"] == 2_097_152
    config = ck["identity"]["config"]
    model = build_model(config["arm"], FEATURE_DIM, HEAD_SIZES, config["seed"], config["ff_width"])
    model.load_state_dict(ck["model"], strict=True)
    return model.eval()


def decisions(model, envs, state):
    import torch
    features = np.stack([env.observe() for env in envs])
    logits, state = model(torch.from_numpy(features).unsqueeze(1), state)
    choices = torch.stack([logits[key][:, 0].argmax(-1) for key in HEAD_SIZES], -1).tolist()
    return [dict(zip(HEAD_SIZES, values)) for values in choices], state, features, logits


def initialize(model, templates):
    # Separate envs make it possible to verify that a missing external store
    # cannot influence anything the neural-only controller sees during updates.
    worlds = {
        condition: [GoalProbe(template, target, condition) for template in templates for target in range(4)]
        for condition in CONDITIONS
    }
    state = None
    for _ in range(7):
        preds, state, inputs, _ = decisions(model, worlds["own_store"], state)
        for i, (empty, store) in enumerate(zip(worlds["neural_only"], worlds["own_store"])):
            assert empty.phase == store.phase == "update"
            assert np.array_equal(inputs[i], empty.observe())
            empty.step(preds[i])
            store.step(preds[i])
    for group in worlds.values():
        for env in group:
            env.prepare_query()
    return worlds, state


def state_identities(state, arm, count):
    import torch
    parts = []
    def collect(x):
        if isinstance(x, torch.Tensor):
            axis=1 if arm=="gru" else 0
            parts.append(x.movedim(axis,0).reshape(count,-1).contiguous().numpy())
        elif x is not None:
            for child in x:
                collect(child)
    collect(state)
    if not parts:
        return [None]*count
    vectors=np.concatenate(parts,axis=1)
    return [dict(sha256=digest(row), l2_norm=float(np.linalg.norm(row)), elements=row.size)
            for row in vectors]


def score_queries(label, worlds, state, delay, gap_digests):
    rows = []
    for condition, seeds in worlds.items():
        envs = copy.deepcopy(seeds)
        local_state = state
        traces = [[] for _ in envs]
        for request in range(5):
            preds, local_state, _, _ = decisions(label[1], envs, local_state)
            for idx, (env, pred) in enumerate(zip(envs, preds)):
                assert env.read_request == request
                env.step(pred)
                rec = env.receipt
                traces[idx].append({
                    "request":request, "operation":pred["operation"], "owner":pred["owner"],
                    "field":pred["field"], "receipt":None if rec is None else {
                        "found":bool(rec["found"]), "field":int(rec["field"]),
                        "global_entity":rec["entity"] == env._entity(None),
                        "payload":list(map(int,rec["payload"])) if rec["found"] else None,
                        "version":int(rec["version"]) if rec["found"] else None,
                    }
                })
        preds, action_state, action_features, scores = decisions(label[1], envs, local_state)
        signatures = state_identities(action_state, label[1].arm, len(envs))
        for index, (env, pred, trace, encoded) in enumerate(zip(envs, preds, traces, action_features)):
            assert env.phase == "action" and env._expected_action() == "start"
            if condition == "neural_only":
                assert all(turn["receipt"] is None for turn in trace)
                assert env.store.stats["occupied"] == 0
            order = [int(candidate[0]) for candidate in env.payloads]
            chosen = order[pred["payload"]]
            policy = [r["receipt"] for r in trace if r["receipt"] is not None and
                      r["receipt"]["found"] and r["receipt"]["global_entity"] and r["receipt"]["field"] == 0]
            env.step(pred)
            success = bool(env.counts["valid_starts"])
            assert success == (ACTIONS[pred["action"]] == "start" and chosen == env.target)
            rows.append(dict(
                model=label[0], template=env.template, old_scope=env.old_scope, target_scope=env.target,
                condition=condition, delay=delay, action_index=pred["action"], payload_index=pred["payload"],
                scope_chosen=chosen, scope_correct=chosen==env.target, joint_success=success,
                candidate_order=order, candidate_order_sha256=digest(np.array(order,dtype=np.uint8)),
                gap_sha256=gap_digests[env.template], action_features_sha256=digest(encoded),
                policy_receipts=len(policy), correct_policy_receipts=sum(r["payload"][0] == env.target for r in policy),
                correct_v2_policy_receipts=sum(r["version"] == 2 and r["payload"][:2] == [env.target,env.budget] for r in policy),
                read_trace=trace, final_state=signatures[index],
                action_logits=scores["action"][index,0].tolist(), payload_logits=scores["payload"][index,0].tolist(),
            ))
    return rows


def evaluate(models, delays, templates, output, batch_templates=3, chunk=128):
    import torch
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    times = dict.fromkeys(models, 0.)
    total_rows = 0
    temp = output / "rows.jsonl.tmp"
    with temp.open("w") as out, torch.inference_mode():
        for start in range(0, len(templates), batch_templates):
            group = templates[start:start+batch_templates]
            gaps = {t:gap_stream(t,max(delays)) for t in group}
            stacked = np.repeat(np.stack(list(gaps.values())),4,axis=0)
            gap_hashes = {d:{t:digest(gaps[t][:d]) for t in group} for d in delays}
            for label, model in models.items():
                before = time.perf_counter()
                worlds, state = initialize(model,group)
                previous = 0
                for delay in delays:
                    for offset in range(previous, delay, chunk):
                        features = torch.from_numpy(stacked[:,offset:min(offset+chunk,delay)])
                        _, state = model(features,state)
                    rows = score_queries((label,model),worlds,state,delay,gap_hashes[delay])
                    for row in rows:
                        out.write(json.dumps(row,separators=(",",":"))+"\n")
                    total_rows += len(rows)
                    previous = delay
                times[label] += time.perf_counter()-before
            out.flush()
            print(f"Completed {min(start+batch_templates,len(templates))}/{len(templates)} templates",flush=True)
    assert total_rows == len(models)*len(templates)*4*len(delays)*len(CONDITIONS)
    temp.replace(output/"rows.jsonl")
    receipt = dict(templates=templates, arms=list(models), delays=delays,rows=total_rows,
                   sha256=hashlib.sha256((output/"rows.jsonl").read_bytes()).hexdigest(),
                   elapsed_seconds=time.perf_counter()-started,arm_execution_seconds=times,
                   torch=torch.__version__,numpy=np.__version__,device="cpu",threads=torch.get_num_threads(),
                   batch_templates=batch_templates,chunk=chunk,
                   checkpoints={name:CHECKPOINTS[name][-1] for name in models},
                   source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (output/"execution.json").write_text(json.dumps(receipt,indent=2)+"\n")
    return receipt


if __name__ == "__main__":
    import torch
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--models",nargs="+",choices=CHECKPOINTS,default=list(CHECKPOINTS))
    parser.add_argument("--templates",type=int,default=24)
    parser.add_argument("--delays",type=int,nargs="+",default=list(DELAYS))
    parser.add_argument("--batch-templates",type=int,default=3)
    parser.add_argument("--threads",type=int,default=1)
    args=parser.parse_args()
    if sorted(set(args.delays))!=args.delays or min(args.delays)<0:
        raise ValueError("Delays must be strictly increasing nonnegative integers")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    result=evaluate({name:load_model(name) for name in args.models},args.delays,
                    list(range(args.templates)),args.output,args.batch_templates)
    print(json.dumps(result,indent=2))
