"""Non-learning checks of exposure, fixed schedules and checkpoint-safe RNGs."""
import json
from pathlib import Path
import random
import tempfile
import unittest
import numpy as np
import torch
from train import (DEFAULT_TARGETS, TARGETS_PER_STEP, TAPE_TOKENS, CONTEXT,
                   capture_rng, restore_rng, atomic_checkpoint, rate_for_step,
                   window_order, canonical_hash)

class TrainingProtocolTests(unittest.TestCase):
    def test_exposure_and_partial_window(self):
        self.assertEqual(DEFAULT_TARGETS, 28217 * TARGETS_PER_STEP)
        self.assertEqual(8192 * TARGETS_PER_STEP, 33554432)
        self.assertEqual((TAPE_TOKENS-1) % CONTEXT, 38)

    def test_order_is_paired_and_seeded(self):
        first=window_order(9401); repeated=window_order(9401); other=window_order(9402)
        self.assertTrue(np.array_equal(first,repeated))
        self.assertFalse(np.array_equal(first[:1000],other[:1000]))
        self.assertEqual(len(first),(TAPE_TOKENS-1)//CONTEXT)
        self.assertEqual(int(first.min()),0)
        self.assertEqual(int(first.max()),len(first)-1)

    def test_schedule_uses_full_budget_not_stage(self):
        full=[rate_for_step(i,8192) for i in range(8192)]
        staged=[rate_for_step(i,8192) for i in range(2)] + [rate_for_step(i,8192) for i in range(2,8192)]
        self.assertEqual(full,staged)
        self.assertAlmostEqual(full[-1],3e-5,places=15)
        self.assertGreater(rate_for_step(8191,28217),full[-1])
        self.assertTrue(all(0<x<=3e-4 for x in full))

    def test_rng_checkpoint_safe_roundtrip(self):
        random.seed(909);np.random.seed(909);torch.manual_seed(909)
        saved=capture_rng()
        expected=(random.random(),np.random.rand(10),torch.randn(10))
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'state.pt'
            atomic_checkpoint(path,{'rng':saved,'steps':0,'model':{'test_tensor':torch.arange(5)}})
            recovered=torch.load(path,map_location='cpu',weights_only=True)
            restore_rng(recovered['rng'])
            observed=(random.random(),np.random.rand(10),torch.randn(10))
        self.assertEqual(expected[0],observed[0])
        self.assertTrue(np.array_equal(expected[1],observed[1]))
        self.assertTrue(torch.equal(expected[2],observed[2]))

    def test_identity_hash_is_order_independent(self):
        self.assertEqual(canonical_hash({'a':1,'b':[2,3]}),canonical_hash({'b':[2,3],'a':1}))
        self.assertNotEqual(canonical_hash({'a':1}),canonical_hash({'a':2}))

if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(TrainingProtocolTests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    Path(__file__).with_name('train_protocol_checks.json').write_text(json.dumps({
        'tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),
        'passed':result.wasSuccessful(),'optimizer_updates':0,'scientific_fits':0,
        'scope':'Exposure/schedule/order/RNG serialization helpers only; no model optimizer trajectory test.'},indent=2)+'\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)
