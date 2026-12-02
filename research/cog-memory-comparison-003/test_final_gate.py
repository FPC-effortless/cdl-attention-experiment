"""Mock-metadata checks only: never read or evaluate the reserved final panel."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import final_evaluate as final


def records():
    result={}
    for index,arm in enumerate(final.ARMS):
        identity={'arm':arm,'continuation_seed':9401,'initialization_seed':41040,
            'budget_steps':8192,'budget_targets':33554432,'batch':32,'context':128,
            'parameters':3745866+index,'window_order_sha256':'mock-fixed-order',
            'source_checkpoint':{'checkpoint_sha256':final.BASE_CHECKPOINT_SHA},
            'sources':{'train.py':'mock-train-sha'},'pair_projection':'factorized',
            'runtime':{'device':f'cuda:{index%2}','device_name':'same GPU','dtype':'float32'}}
        receipt={'arm':arm,'continuation_seed':9401,'training_complete':True,
            'steps':8192,'exposure':33554432,'budget_targets':33554432,
            'identity_sha256':final.canonical_hash(identity)}
        result[arm]={'identity':identity,'receipt':receipt,'checkpoint_sha256':f'mock-{arm}'}
    return result


class FinalGateTests(unittest.TestCase):
    def test_complete_matched_metadata_passes(self):
        common=final.validate_fit_records(records())
        self.assertEqual(common['budget_steps'],8192)
        self.assertEqual(common['runtime']['device'],'cuda')
        self.assertNotIn('parameters',common)

    def test_missing_or_partial_arm_blocks(self):
        missing=records();missing.pop('wider')
        with self.assertRaises(final.GateNotReady):final.validate_fit_records(missing)
        partial=records();partial['pairs']['receipt']['steps']=8191
        with self.assertRaises(final.GateNotReady):final.validate_fit_records(partial)

    def test_changed_order_or_projection_blocks(self):
        for field,value in [('window_order_sha256','different'),('pair_projection','concatenated')]:
            changed=records();identity=changed['pairs']['identity'];identity[field]=value
            changed['pairs']['receipt']['identity_sha256']=final.canonical_hash(identity)
            with self.assertRaises(ValueError):final.validate_fit_records(changed)

    def test_wrong_base_or_receipt_hash_blocks(self):
        changed=records();identity=changed['pairs']['identity']
        identity['source_checkpoint']['checkpoint_sha256']='wrong'
        changed['pairs']['receipt']['identity_sha256']=final.canonical_hash(identity)
        with self.assertRaises(ValueError):final.validate_fit_records(changed)
        changed=records();changed['pairs']['receipt']['identity_sha256']='wrong'
        with self.assertRaises(ValueError):final.validate_fit_records(changed)

    def test_incomplete_gate_never_opens_reserved_panel(self):
        with tempfile.TemporaryDirectory() as directory:
            args=SimpleNamespace(out=Path(directory),data=Path(directory)/'not-read',
                checkpoint=Path(directory)/'not-read.pt',seed=9401,device='cpu',threads=1,
                microbatch=4,head_chunk=128,gate_only=False)
            with patch.object(final,'verify_completed_fits',side_effect=final.GateNotReady('partial fit')):
                with patch.object(final,'read_final_panel',side_effect=AssertionError('panel access forbidden')) as reader:
                    self.assertEqual(final.evaluate(args),3)
                    reader.assert_not_called()
            receipt=json.loads((args.out/'final_evaluation_gate.json').read_text())
            self.assertIs(receipt['final_panel_opened'],False)

    def test_gate_only_never_opens_reserved_panel(self):
        fake=records();common=final.validate_fit_records(fake)
        with tempfile.TemporaryDirectory() as directory:
            args=SimpleNamespace(out=Path(directory),data=Path(directory)/'not-read',
                checkpoint=Path(directory)/'mock.pt',seed=9401,device='cpu',threads=1,
                microbatch=4,head_chunk=128,gate_only=True)
            with patch.object(final,'verify_completed_fits',return_value=(fake,common)):
                with patch.object(final,'sha',return_value=final.BASE_CHECKPOINT_SHA):
                    with patch.object(final,'read_final_panel',side_effect=AssertionError('panel access forbidden')) as reader:
                        self.assertEqual(final.evaluate(args),0)
                        reader.assert_not_called()

    def test_paired_bootstrap_constant_contrasts(self):
        original=np.linspace(1.,3.,384)
        data={'original':original,'pairs':original-.1,'independent':original+.2,'wider':original-.05}
        result=final.paired_bootstrap(data)
        for name,expected in [('original',-.1),('independent',-.3),('wider',-.05)]:
            value=result[f'pairs_minus_{name}']
            self.assertAlmostEqual(value['mean_delta_nats'],expected,places=14)
            np.testing.assert_allclose(value['percentile_95_interval'],[expected,expected],rtol=0,atol=1e-14)
            self.assertFalse(value['captures_training_seed_uncertainty'])


if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(FinalGateTests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    Path(__file__).with_name('final_gate_checks.json').write_text(json.dumps({
        'tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),
        'passed':result.wasSuccessful(),'reserved_panel_accesses':0,'model_evaluations':0,
        'scope':'Mock fit metadata and synthetic constant-difference bootstrap helper checks only.'},indent=2)+'\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)
