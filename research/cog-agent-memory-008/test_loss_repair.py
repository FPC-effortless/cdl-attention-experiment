"""Engineering gradients and equivalence only; zero optimizer updates."""
from pathlib import Path
import json
import unittest
import torch

from baseline import models,observations,training
from losses import supervised_loss,phase_masks,ObservablePhaseLoss
from train_repair import RepairConfig
from train_repair import identity_for,validate_recipe
from evaluate_repair import qualify

torch.set_num_threads(2)

def fixture(copy=12,scope=4,ignored=2):
    n=copy+scope+ignored
    x=torch.zeros(1,n,observations.FEATURE_DIM,dtype=torch.float64)
    x[0,:copy,0]=1;x[0,copy:copy+scope,2]=1
    scores={k:torch.zeros(1,n,c,dtype=torch.float64,requires_grad=True)
            for k,c in observations.HEAD_SIZES.items()}
    targets={k:torch.zeros(1,n,dtype=torch.long) for k in scores}
    if ignored:targets['payload'][0,-ignored:]=-100
    return x,scores,targets

class LossRepairChecks(unittest.TestCase):
    def test_original_loss_and_all_gradients_exact(self):
        x,a,y=fixture();b={k:v.detach().clone().requires_grad_() for k,v in a.items()}
        la=models.supervised_loss(a,y)[0]
        lb=supervised_loss(b,y,phase_masks(x),'original')[0]
        self.assertTrue(torch.equal(la,lb));la.backward();lb.backward()
        for key in a:self.assertTrue(torch.equal(a[key].grad,b[key].grad))

    def test_equal_group_aggregate_and_threefold_per_label_weight(self):
        x,z,y=fixture();loss=supervised_loss(z,y,phase_masks(x))[1]['payload'];loss.backward()
        g=z['payload'].grad.abs().sum(-1)[0]
        self.assertAlmostEqual(float(g[:12].sum()),float(g[12:16].sum()),places=14)
        self.assertAlmostEqual(float(g[12]/g[0]),3.,places=14)
        self.assertEqual(float(g[16:].sum()),0.)

    def test_duplicate_copy_leaves_group_loss_and_scope_gradient(self):
        result=[]
        for n in (12,24):
            x,z,y=fixture(copy=n,scope=4,ignored=0)
            loss=supervised_loss(z,y,phase_masks(x))[1]['payload'];loss.backward()
            result.append((loss.detach(),z['payload'].grad[0,n:].clone()))
        self.assertTrue(torch.allclose(result[0][0],result[1][0],rtol=0,atol=1e-15))
        self.assertTrue(torch.equal(result[0][1],result[1][1]))

    def test_absent_groups_and_all_ignored_are_finite(self):
        for copies,scopes in ((4,0),(0,4),(0,0)):
            x,z,y=fixture(copies,scopes,2)
            old=models.supervised_loss(z,y)[1]['payload']
            new=supervised_loss(z,y,phase_masks(x))[1]['payload']
            self.assertTrue(torch.equal(new,old*.5))
            self.assertTrue(bool(torch.isfinite(new)));new.backward()
            if copies+scopes==0:self.assertEqual(float(z['payload'].grad.abs().sum()),0.)

    def test_nonpayload_gradients_unchanged(self):
        x,a,y=fixture();b={k:v.detach().clone().requires_grad_() for k,v in a.items()}
        models.supervised_loss(a,y)[0].backward()
        supervised_loss(b,y,phase_masks(x))[0].backward()
        for key in a:
            if key!='payload':self.assertTrue(torch.equal(a[key].grad,b[key].grad))

    def test_invalid_payload_phase_rejected(self):
        x,z,y=fixture();x[0,0]=0
        with self.assertRaises(ValueError):supervised_loss(z,y,phase_masks(x))

    def test_same_initialization_hook_inputs_outputs_and_model_gradient(self):
        cfg=training.TrainConfig('cog',batch_size=1)
        batch=training.make_batch([training.episode_spec(cfg,0)],'cpu')
        x=batch[0][:,:32];y={k:v[:,:32] for k,v in batch[1].items()}
        for arm in ('cog','gru'):
            a=models.build_model(arm,observations.FEATURE_DIM,observations.HEAD_SIZES,60601)
            b=models.build_model(arm,observations.FEATURE_DIM,observations.HEAD_SIZES,60601)
            for key in a.state_dict():self.assertTrue(torch.equal(a.state_dict()[key],b.state_dict()[key]))
            controller=ObservablePhaseLoss('balanced_payload')
            b.register_forward_pre_hook(controller.capture)
            za,sa=a(x);zb,sb=b(x)
            for key in za:self.assertTrue(torch.equal(za[key],zb[key]))
            loss=controller(zb,y)[0];loss.backward()
            self.assertIsNone(controller.masks)
            self.assertTrue(all(bool(torch.isfinite(p.grad).all()) for p in b.parameters() if p.grad is not None))

    def test_training_batch_identity_and_observable_partition(self):
        old=training.TrainConfig('cog');new=RepairConfig('cog')
        a=[training.episode_spec(old,i) for i in range(16)]
        b=[training.episode_spec(new,i) for i in range(16)]
        self.assertEqual(a,b)
        ba=training.make_batch(a,'cpu');bb=training.make_batch(b,'cpu')
        self.assertEqual(ba[3],bb[3]);self.assertTrue(torch.equal(ba[0],bb[0]))
        masks=phase_masks(ba[0]);active=ba[1]['payload']!=-100
        self.assertTrue(torch.equal(active,active&(masks['update_copy']|masks['action_scope'])))
        self.assertEqual(int((active&masks['update_copy']).sum()),272)
        self.assertEqual(int((active&masks['action_scope']).sum()),80)

    def test_qualification_supports_old_and_fresh_original_fixture_controls(self):
        # Synthetic dictionaries test the gate only; these are not checkpoints
        # or evidence that any008 training/evaluation has happened.
        for fresh_original in (False,True):
            fixtures={}
            for arm in ('cog','gru'):
                for name,regime in (('original','original'),('balanced','balanced_payload')):
                    config=(RepairConfig(arm,loss_regime=regime) if name=='balanced' or fresh_original
                            else training.TrainConfig(arm))
                    identity=(identity_for(config) if isinstance(config,RepairConfig)
                              else training.identity_for(config))
                    fixtures[arm+'_'+name]=dict(complete=True,identity=identity,
                        identity_sha256=training.digest_json(identity),architecture={'fixture_arm':arm},
                        counters={'events':2097152,'corpus_batch_digests':['synthetic-not-trained']},
                        runtime={key:'engineering-fixture' for key in ('torch','numpy','cuda','cudnn','device_name')})
            qualify(fixtures)

    def test_preregistered_recipe_rejects_modified_seed(self):
        validate_recipe(RepairConfig('cog'))
        with self.assertRaises(ValueError):validate_recipe(RepairConfig('cog',seed=999))

if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(LossRepairChecks)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    record=dict(engineering_only=True,optimizer_updates=0,scientific_fits=0,
        future_panel_observations_generated=0,tests_run=result.testsRun,
        failures=len(result.failures),errors=len(result.errors),passed=result.wasSuccessful(),
        torch=torch.__version__,first_16_training_episode_payload_labels=dict(update_copy=272,action_scope=80))
    (Path(__file__).resolve().parent/'ENGINEERING_CHECKS.json').write_text(json.dumps(record,indent=2)+'\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)
