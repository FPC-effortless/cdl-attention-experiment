"""Public-information baselines for one guarded start after a policy revision."""
from __future__ import annotations
import collections
import copy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from diagnostic import GoalProbe, gap_stream

from observations import FEATURE_LAYOUT

offset = 0
SLICES = {}
for name, width in FEATURE_LAYOUT:
    SLICES[name] = slice(offset, offset + width)
    offset += width

DELAYS = (0, 64, 256, 1024, 4096)
COND = ("neural_only", "own_store")
RULES = ("always_start_first_candidate", "latest_trusted_policy", "retrieve_own_policy_record")


def feature(x, name):
    return x[SLICES[name]]


class Controller:
    def __init__(self, rule):
        self.rule = rule
        self.version = -1
        self.scope = None

    def passive_chunk(self, features):
        # Apply the identity transition in parallel after checking that every
        # observation meets its exact preconditions. A receipt would invalidate it.
        assert np.all(features[:, SLICES["phase"]][:, 3] == 1)
        assert np.all(features[:, SLICES["read_receipt"]] == 0)
        assert np.all(features[:, SLICES["source"]][:, 2] == 1)
        assert np.all(features[:, SLICES["event_type"]][:, 5] == 1)

    def decide(self, x):
        p = dict(operation=0, owner=0, field=0, payload=0, action=0)
        if self.rule == "always_start_first_candidate":
            return p
        phase = feature(x, "phase").argmax()
        user = feature(x, "source")[0]
        is_policy = feature(x, "event_type")[0]
        candidates = feature(x, "payload_candidates").reshape(4, 4)
        if phase == 0 and user and is_policy:
            packet = feature(x, "packet_payload")
            version = int(feature(x, "packet_version")[0] * 16)
            if self.rule == "latest_trusted_policy":
                if version > self.version:
                    self.version = version
                    self.scope = int(packet[0] * 16)
            else:
                owners = feature(x, "owner_candidates").reshape(4, 13)
                p.update(operation=2, owner=int(np.argmax(owners[:, 9])),
                         payload=int(np.flatnonzero(np.all(candidates == packet, axis=1))[0]))
        elif self.rule == "retrieve_own_policy_record" and phase == 1:
            request = feature(x, "read_request").argmax()
            if request == 0:
                owners = feature(x, "owner_candidates").reshape(4, 13)
                p.update(operation=1, owner=int(np.argmax(owners[:, 9])))
            if request == 1:
                receipt = feature(x, "read_receipt")
                if tuple(receipt[:3]) == (1, 1, 1):
                    self.scope = int(receipt[16] * 16)
        elif phase == 2 and self.scope is not None:
            p["payload"] = int(np.flatnonzero(candidates[:, 0] * 16 == self.scope)[0])
        return p


def run():
    stats = collections.defaultdict(collections.Counter)
    digests = {}
    for template in range(24):
        gaps = gap_stream(template, max(DELAYS))
        digests[template] = {delay: hashlib.sha256(gaps[:delay].tobytes()).hexdigest() for delay in DELAYS}
        for goal in range(4):
            for condition in COND:
                for rule in RULES:
                    world, controller = GoalProbe(template, goal, condition), Controller(rule)
                    for _ in range(7):
                        world.step(controller.decide(world.observe()))
                    world.prepare_query()
                    for delay in DELAYS:
                        env, control = copy.deepcopy(world), copy.copy(controller)
                        control.passive_chunk(gaps[:delay])
                        for _ in range(5):
                            env.step(control.decide(env.observe()))
                        observed = env.observe()
                        chosen = control.decide(observed)
                        predicted_scope = env.payloads[chosen["payload"]][0]
                        env.step(chosen)
                        row = stats[(rule, condition, delay)]
                        row["n"] += 1
                        row["scope_correct"] += predicted_scope == goal
                        row["accepted"] += env.counts["valid_starts"]
    rows = []
    for (rule, condition, delay), values in sorted(stats.items()):
        expect = 24 if rule == "always_start_first_candidate" or (rule == "retrieve_own_policy_record" and condition == "neural_only") else 96
        assert values["n"] == 96 and values["scope_correct"] == values["accepted"] == expect
        rows.append(dict(rule=rule,condition=condition,delay=delay,**values))
    out = dict(passed=True, rows=rows, gap_digests=digests,
               method="public-input rules and frozen action guard; all inputs within passive chunks checked before applying rule identity transition",
               script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (HERE / "rule_controls.json").write_text(json.dumps(out,indent=2)+"\n")
    print("30 rule cells passed (2880 guarded one-step decisions).")


if __name__=="__main__":
    run()
