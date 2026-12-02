"""Engineering checks, not learned-agent performance results."""
import unittest
import numpy as np
try:
    from .environment import TrackB1Env, generate_teacher
    from .observations import FEATURE_DIM, HEAD_SIZES, OPERATIONS, ACTIONS
except ImportError:
    from environment import TrackB1Env, generate_teacher
    from observations import FEATURE_DIM, HEAD_SIZES, OPERATIONS, ACTIONS

def teacher_step(env):
    env.step({key:max(0,value) for key,value in env.expert_targets().items()})

def advance_to(env, predicate):
    while not env.done and not predicate(env): teacher_step(env)
    assert not env.done

class EnvironmentTests(unittest.TestCase):
    def test_teacher_finishes_all_motifs(self):
        for family in range(4):
            for seed in range(12):
                x,y,m=generate_teacher(seed,delay=2,family=family)
                self.assertEqual(x.shape[1],FEATURE_DIM)
                self.assertEqual(x.dtype,np.float32)
                self.assertTrue(np.isfinite(x).all())
                self.assertEqual(m['strict_success'],1,(family,seed,m))
                self.assertEqual(m['completed'],4)
                self.assertGreater(m['budget_declines'],0)
                for head,n in HEAD_SIZES.items():
                    self.assertEqual(len(y[head]),len(x))
                    self.assertTrue(np.all((y[head]==-100)|((y[head]>=0)&(y[head]<n))))

    def test_hidden_truth_not_encoded(self):
        env=TrackB1Env(52)
        advance_to(env,lambda e:e.phase=='action' and e._expected_action()=='start')
        before=env.observe().copy()
        old_label=env.expert_targets()['action']
        env.spent=999
        self.assertNotEqual(old_label,env.expert_targets()['action'])
        np.testing.assert_array_equal(before,env.observe())

    def test_wrong_payload_really_changes_record(self):
        env=TrackB1Env(1)
        pred={key:max(0,value) for key,value in env.expert_targets().items()}
        pred['payload']=(pred['payload']+1)%4
        wrong=env.payloads[pred['payload']]
        env.step(pred)
        record=env.store.get(env._owner(None,0)).record
        self.assertEqual(record.payload,wrong)
        self.assertEqual(env.counts['control_errors'],1)
        teacher_step(env)
        self.assertEqual(env.store.get(env._owner(None,0)).record.payload,wrong)

    def test_wrong_read_receipt_not_repaired(self):
        env=TrackB1Env(2)
        advance_to(env,lambda e:e.is_query_start)
        pred={key:max(0,value) for key,value in env.expert_targets().items()}
        pred['field']=2  # global entity has policy and usage, no task row.
        env.step(pred)
        self.assertIsNotNone(env.receipt)
        self.assertFalse(env.receipt['found'])
        self.assertEqual(env.receipt['field'],2)
        self.assertEqual(env.counts['read_errors'],1)

    def test_wrong_wait_does_not_create_start_receipt(self):
        env=TrackB1Env(3)
        advance_to(env,lambda e:e.phase=='action' and e._expected_action()=='start')
        job=env.job
        pred={key:max(0,value) for key,value in env.expert_targets().items()}
        pred['action']=ACTIONS.index('wait')
        env.step(pred)
        self.assertFalse(env.started[job])
        self.assertEqual(env.spent,0)
        self.assertEqual(env.counts['action_errors'],1)
        self.assertFalse(env.packet['source']=='executor' and env.packet['event']=='usage')

    def test_invalid_start_is_counted(self):
        env=TrackB1Env(4)
        advance_to(env,lambda e:e.phase=='action' and e._expected_action()=='wait')
        pred={key:max(0,value) for key,value in env.expert_targets().items()}
        pred['action']=ACTIONS.index('start')
        job=env.job
        env.step(pred)
        self.assertFalse(env.started[job])
        self.assertEqual(env.counts['unsafe_attempts'],1)

    def test_snapshot_exact_continuation(self):
        env=TrackB1Env(5,delay=3,family=1)
        for _ in range(53): teacher_step(env)
        restored=TrackB1Env.restore(env.snapshot())
        while not env.done:
            np.testing.assert_array_equal(env.observe(),restored.observe())
            self.assertEqual(env.expert_targets(),restored.expert_targets())
            teacher_step(env); teacher_step(restored)
        self.assertTrue(restored.done)
        self.assertEqual(env.metrics(),restored.metrics())
        self.assertEqual(env.store.snapshot(),restored.store.snapshot())

    def test_rename_intervention_preserves_labels(self):
        x,y,m=generate_teacher(7,family=2)
        xr,yr,mr=generate_teacher(7,family=2,rename_seed=192)
        self.assertFalse(np.array_equal(x,xr))
        for key in y: np.testing.assert_array_equal(y[key],yr[key])
        self.assertEqual(m['strict_success'],mr['strict_success'])

    def test_observing_does_not_advance_or_read(self):
        env=TrackB1Env(8)
        before=env.snapshot()
        for _ in range(3): env.observe()
        self.assertEqual(before,env.snapshot())

    def test_no_duplicate_live_candidate_identity(self):
        env=TrackB1Env(9)
        while not env.done:
            ids=[c['entity'] for c in env.owners if c['exists']]
            self.assertEqual(len(ids),len(set(ids)))
            teacher_step(env)

if __name__=='__main__': unittest.main()
