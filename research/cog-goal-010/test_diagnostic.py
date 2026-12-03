"""Targeted checks for contamination across counterfactuals and gap indexing."""
from collections import Counter
import unittest
import numpy as np

from diagnostic import CONDITIONS, GoalProbe, gap_stream, digest
from observations import FEATURE_LAYOUT, OPERATIONS


def public_start_state(template, target, condition):
    env = GoalProbe(template, target, condition)
    while env.phase == "update":
        labels = env.expert_targets()
        env.step({key:max(0, val) for key, val in labels.items()})
    env.prepare_query()
    return env


class ProbeChecks(unittest.TestCase):
    def test_query_has_no_target_channel_other_than_real_receipts(self):
        offset = sum(width for name,width in FEATURE_LAYOUT[:10])
        receipt = slice(offset, offset+24)
        for template in range(24):
            examples = [public_start_state(template,target,condition) for target in range(4)
                        for condition in CONDITIONS]
            for turn in range(6):
                observations = np.stack([env.observe() for env in examples])
                # Any possible scope signal in this fixed five-read script must
                # enter via the actual store receipt, not a reordered candidate list.
                self.assertTrue(np.all(observations[:,:receipt.start]==observations[0,:receipt.start]))
                self.assertTrue(np.all(observations[:,receipt.stop:]==observations[0,receipt.stop:]))
                self.assertTrue(np.all(observations[::2,receipt]==0))
                if turn==5:
                    for index,env in enumerate(examples):
                        self.assertEqual(env.payloads[env.expert_targets()['payload']][0],index//2)
                    break
                for env in examples:
                    labels = env.expert_targets()
                    env.step({key:max(0,val) for key,val in labels.items()})
                    if turn==0 and env.condition=="own_store":
                        self.assertEqual(env.receipt["version"],2)
                        self.assertEqual(env.receipt["payload"][0],env.target)

    def test_balanced_permutations_and_revision_controls(self):
        positions=Counter()
        through=Counter()
        orders=set()
        for template in range(24):
            for target in range(4):
                env=public_start_state(template,target,"neural_only")
                self.assertEqual(env.scope,target)
                self.assertEqual(env.policy_version,2)
                self.assertEqual(env.store.stats["occupied"],0)
                while env.phase=="read":
                    env.step({"operation":OPERATIONS.index("skip")})
                order=tuple(q[0] for q in env.payloads)
                self.assertEqual(set(order), set(range(4)))
                positions[order.index(target)]+=1
                through[env.old_scope==target]+=1
                orders.add(order)
        self.assertEqual(set(positions.values()),{24})
        self.assertEqual(len(orders),24)
        self.assertEqual(through,{False:72,True:24})

    def test_distractor_prefix_and_no_world_effect(self):
        gap=gap_stream(5,64)
        np.testing.assert_array_equal(gap[:32],gap_stream(5,32))
        self.assertFalse(np.array_equal(gap,gap_stream(6,64)))
        for condition in CONDITIONS:
            env=public_start_state(5,1,condition)
            immutable=(env.scope,env.budget,env.spent,tuple(env.started),tuple(env.completed))
            origin=env.store.snapshot()
            # Native TrackB1.step on a delay ignores all neural predictions.
            # Save query continuation then feed an actual native delay externally.
            env.phase="delay";env.packet=env._packet("distractor","external")
            env.queue.clear()
            env.step(dict(operation=OPERATIONS.index("upsert"),owner=0,field=0,payload=2,action=0))
            self.assertEqual(origin,env.store.snapshot())
            self.assertEqual(immutable,(env.scope,env.budget,env.spent,tuple(env.started),tuple(env.completed)))


if __name__=="__main__":
    unittest.main()
