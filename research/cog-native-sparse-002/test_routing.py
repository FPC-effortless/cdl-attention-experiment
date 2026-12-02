"""CPU engineering checks of routing formulas, gradients and counterexamples."""
import hashlib
import json
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / 'cog040_native_sparse_impl'))
from routing import route_scores, soft_balance_loss
from grouped_ffn import GroupedCogFFN

RECORDS = []


def record(name, **values):
    RECORDS.append(dict(name=name, **values))


class RoutingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_selected_rule_matches_001(self):
        for dtype in (torch.float32, torch.float64):
            torch.manual_seed(40100)
            source = torch.nn.Sequential(torch.nn.Linear(64,1690),torch.nn.GELU(),torch.nn.Linear(1690,64)).to(dtype)
            for k in (2,5,10):
                module = GroupedCogFFN.from_sequential(source,groups=10,mode='routed',active_groups=k,router_seed=40101)
                x = torch.randn(2,7,64,dtype=dtype)
                old = module.route_details(x)
                new = route_scores(module.router(x),k)
                self.assertTrue(torch.equal(old['indices'],new['indices']))
                self.assertTrue(torch.equal(old['coefficients'],new['coefficients']))
                self.assertIsNone(new['auxiliary'])
                record('selected_matches_001',dtype=str(dtype),k=k,exact=True)

    def test_analytic_task_gradients(self):
        scores0 = torch.tensor([[.1,-.8,.7,1.3,-.4],[.6,-1.,.3,-.2,.9]],dtype=torch.float64)
        contributions = torch.tensor([[.9,-.4,.3,1.1,-.7],[-.3,.7,.2,-.1,1.4]],dtype=torch.float64)
        for mode,k in [('selected_softmax',2),('selected_softmax',4),('full_softmax',1),('full_softmax',2),('full_softmax',5)]:
            scores = scores0.clone().requires_grad_(True)
            routed = route_scores(scores,k,mode)
            idx = routed['indices']; weights = routed['coefficients']
            loss = (weights*contributions.gather(-1,idx)).sum()
            actual, = torch.autograd.grad(loss,scores)
            active = torch.zeros_like(scores).scatter(-1,idx,1)
            if mode=='full_softmax':
                # Independent stable exponentiation, then exact analytic derivative.
                exponent = (scores0-scores0.max(-1,keepdim=True).values).exp()
                p = exponent/exponent.sum(-1,keepdim=True)
                expected = 5*p*(active*contributions-(p*active*contributions).sum(-1,keepdim=True))
            else:
                selected = scores0.gather(-1,idx)
                exponent = (selected-selected.max(-1,keepdim=True).values).exp()
                p = exponent/exponent.sum(-1,keepdim=True)
                c = contributions.gather(-1,idx)
                expected = torch.zeros_like(scores).scatter(-1,idx,5*p*(c-(p*c).sum(-1,keepdim=True)))
            error = float((actual-expected).abs().max())
            torch.testing.assert_close(actual,expected,atol=2e-15,rtol=2e-14)
            if mode=='selected_softmax': self.assertTrue(torch.equal(actual[active==0],torch.zeros_like(actual[active==0])))
            elif k<5: self.assertTrue(bool((actual[active==0].abs()>0).all()))
            record('analytic_task_gradient',mode=mode,k=k,max_absolute_error=error)

    def test_full_softmax_finite_difference_and_k1(self):
        scores = torch.tensor([[1.4,-.7,.5,.1]],dtype=torch.float64,requires_grad=True)
        c = torch.tensor([[.8,-.5,.3,1.2]],dtype=torch.float64)
        def objective(v,k):
            r=route_scores(v,k,'full_softmax')
            return (r['coefficients']*c.gather(-1,r['indices'])).sum()
        for k in (1,2):
            analytic,=torch.autograd.grad(objective(scores,k),scores)
            numeric=torch.zeros_like(scores);eps=1e-6
            for j in range(4):
                plus=scores.detach().clone();minus=plus.clone();plus[0,j]+=eps;minus[0,j]-=eps
                numeric[0,j]=(objective(plus,k)-objective(minus,k))/(2*eps)
            err=float((analytic-numeric).abs().max())
            self.assertLess(err,1e-9)
            self.assertTrue(bool((analytic.abs()>0).all()))
            record('full_softmax_finite_difference',k=k,max_absolute_error=err)
        with self.assertRaises(ValueError): route_scores(scores,1,'selected_softmax')

    def test_unselected_expert_credit_is_absent(self):
        scores=torch.tensor([[1.4,-.7,.5,.1]],dtype=torch.float64,requires_grad=True)
        group_values=torch.tensor([[.8,-.5,.3,1.2]],dtype=torch.float64,requires_grad=True)
        r=route_scores(scores,1,'full_softmax')
        loss=(r['coefficients']*group_values.gather(-1,r['indices'])).sum()
        sg,vg=torch.autograd.grad(loss,(scores,group_values))
        self.assertTrue(bool((sg.abs()>0).all()))
        self.assertTrue(torch.equal(vg[0,1:],torch.zeros(3,dtype=torch.float64)))
        self.assertGreater(float(vg[0,0]),0)
        record('unselected_group_values_receive_no_task_gradient',score_gradient=sg.tolist(),group_value_gradient=vg.tolist())

    def test_balance_gradient_and_optional_auxiliary(self):
        scores=torch.tensor([[1.4,-.7,.5,.1],[.3,-.5,.7,.4]],dtype=torch.float64,requires_grad=True)
        loss=soft_balance_loss(scores)
        actual,=torch.autograd.grad(loss,scores)
        with torch.no_grad():
            exponent=(scores-scores.max(-1,keepdim=True).values).exp();p=exponent/exponent.sum(-1,keepdim=True)
            q=p.mean(0);expected=(2*4/2)*p*(q-(p*q).sum(-1,keepdim=True))
        torch.testing.assert_close(actual,expected,atol=2e-15,rtol=2e-14)
        for mode in ('selected_softmax','full_softmax'):
            enabled=route_scores(scores,2,mode,compute_auxiliary=True)
            disabled=route_scores(scores,2,mode)
            torch.testing.assert_close(enabled['auxiliary'],loss,atol=0,rtol=0)
            self.assertIsNone(disabled['auxiliary'])
            self.assertTrue(torch.equal(enabled['coefficients'],disabled['coefficients']))
        record('balance_derivative',loss=float(loss.detach()),max_absolute_error=float((actual-expected).abs().max()))

    def test_balanced_probabilities_do_not_guarantee_balanced_hard_routes(self):
        p=torch.tensor([[.51,.49]]*9+[[.41,.59]],dtype=torch.float64)
        scores=p.log().requires_grad_(True)
        loss=soft_balance_loss(scores);gradient,=torch.autograd.grad(loss,scores)
        route=route_scores(scores,1,'full_softmax');counts=torch.bincount(route['indices'].flatten(),minlength=2)
        self.assertEqual(counts.tolist(),[9,1]);self.assertLess(abs(float(loss.detach())),1e-14)
        self.assertLess(float(gradient.abs().max()),1e-14)
        equal=torch.zeros(10,4,dtype=torch.float64,requires_grad=True)
        tied=route_scores(equal,2,compute_auxiliary=True)
        self.assertTrue(torch.equal(tied['indices'],torch.tensor([[0,1]]*10)))
        self.assertEqual(float(tied['auxiliary'].detach()),0)
        record('soft_balance_counterexample_without_ties',hard_counts=counts.tolist(),loss=float(loss.detach()),max_gradient=float(gradient.abs().max()))
        record('uniform_tie_counterexample',hard_counts=[10,10,0,0],loss=0)

    def test_amplitude_scaling_and_no_automatic_dense_equivalence(self):
        scores=torch.zeros(3,10,dtype=torch.float64)
        for k in (2,5,10):
            selected=route_scores(scores,k);full=route_scores(scores,k,'full_softmax')
            torch.testing.assert_close(selected['coefficients'],torch.full((3,k),10/k,dtype=torch.float64),atol=1e-15,rtol=0)
            torch.testing.assert_close(full['coefficients'],torch.ones(3,k,dtype=torch.float64),atol=1e-15,rtol=0)
            record('uniform_amplitude',k=k,selected_coefficient=10/k,full_coefficient=1.,selected_total=10.,full_total=float(k))
        nonuniform=route_scores(torch.tensor([[0.,1.,2.,3.]],dtype=torch.float64),4,'full_softmax')
        self.assertFalse(torch.allclose(nonuniform['coefficients'],torch.ones(1,4,dtype=torch.float64)))
        record('full_k_all_nonuniform_is_not_unit_weight_dense',coefficients=nonuniform['coefficients'].tolist())

    def test_shapes_low_precision_and_validation(self):
        for dtype in (torch.float16,torch.bfloat16,torch.float32,torch.float64):
            scores=torch.tensor([[[1000.,999.,-1000.,0.]]],dtype=dtype)
            for mode in ('selected_softmax','full_softmax'):
                r=route_scores(scores,2,mode,compute_auxiliary=True)
                self.assertEqual(tuple(r['indices'].shape),(1,1,2))
                self.assertEqual(r['coefficients'].dtype,dtype)
                self.assertTrue(bool(torch.isfinite(r['coefficients']).all()))
                self.assertTrue(bool(torch.isfinite(r['auxiliary']).all()))
                if dtype in (torch.float16,torch.bfloat16): self.assertEqual(r['auxiliary'].dtype,torch.float32)
            record('dtype_stability',dtype=str(dtype),passed=True)
        for shape in [(4,),(2,3,4),(0,4),(2,0,4)]:
            scores=torch.zeros(shape,dtype=torch.float64,requires_grad=True)
            r=route_scores(scores,2,compute_auxiliary=True)
            self.assertEqual(tuple(r['indices'].shape),(*shape[:-1],2))
            self.assertTrue(bool(torch.isfinite(r['auxiliary'])))
            r['auxiliary'].backward()
            self.assertTrue(bool(torch.isfinite(scores.grad).all()))
        with self.assertRaises(ValueError): route_scores(torch.zeros(4),2,'unknown')
        with self.assertRaises(ValueError): route_scores(torch.zeros(4),True)
        with self.assertRaises(TypeError): route_scores(torch.zeros(4,dtype=torch.int64),2)
        with self.assertRaises(TypeError): route_scores(torch.zeros(4),2,coefficient_dtype=torch.int64)
        record('shape_empty_and_invalid_arguments',passed=True)


if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(RoutingTests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    payload=dict(engineering_only=True,scientific_fits=0,torch=str(torch.__version__),
        tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),passed=result.wasSuccessful(),
        routing_source_sha256=hashlib.sha256((ROOT/'routing.py').read_bytes()).hexdigest(),
        test_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        records=RECORDS,
        limits=['CPU only; no model quality/training fit/benchmark.',
                'Task derivatives are checked within fixed top-K support, away from selection boundaries.',
                'Group-output credit test uses explicit differentiable group values, not executed FFN projections.'])
    (ROOT/'routing_test_results.json').write_text(json.dumps(payload,indent=2)+'\n')
    sys.exit(0 if result.wasSuccessful() else 1)
