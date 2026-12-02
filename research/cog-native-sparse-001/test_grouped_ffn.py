"""Independent engineering checks for GroupedCogFFN, not language results.

The routed oracle evaluates the ORIGINAL dense affine maps and masks hidden
units using independently calculated routing. It does not reuse grouped
execution or flat_parameters to obtain its expected output or gradients.
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
from pathlib import Path
import sys
import time
import unittest
from unittest import mock

import torch
from torch import nn
from torch.nn import functional as F

from grouped_ffn import GroupedCogFFN

HERE = Path(__file__).resolve().parent
METRICS = []


def source(dtype=torch.float64, d=7, ff=30, out=5, bias=True, approximate='none'):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(40041)
        return nn.Sequential(nn.Linear(d, ff, bias=bias, dtype=dtype),
                             nn.GELU(approximate=approximate),
                             nn.Linear(ff, out, bias=bias, dtype=dtype))


def sample(shape, dtype, seed=40042):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed),
                       dtype=dtype)*.3


def source_grads(base):
    return {'w1': base[0].weight.grad, 'b1': base[0].bias.grad if base[0].bias is not None else None,
            'w2': base[2].weight.grad, 'b2': base[2].bias.grad if base[2].bias is not None else None}


def grouped_grads(grouped):
    return {'w1': grouped.w1.grad.reshape(grouped.hidden_dim, grouped.input_dim),
            'b1': None if grouped.b1 is None else grouped.b1.grad.reshape(grouped.hidden_dim),
            'w2': grouped.w2.grad.permute(1, 0, 2).reshape(grouped.output_dim, grouped.hidden_dim),
            'b2': None if grouped.b2 is None else grouped.b2.grad}


def objective(y):
    weights = torch.linspace(-.7, 1.1, y.numel(), dtype=y.dtype).reshape(y.shape)
    return (weights*y).sum()+.17*y.square().sum()


def routed_dense_oracle(base, router, x, groups, active):
    """Dense source calculation with a per-unit mask; no grouped projections."""
    scores = F.linear(x, router.weight, router.bias)
    order = torch.argsort(scores, dim=-1, descending=True, stable=True)
    indices = order[..., :active]
    selected = scores.gather(-1, indices)
    weights = groups*torch.softmax(selected, dim=-1)
    group_mask = torch.zeros_like(scores).scatter(-1, indices, weights)
    unit_mask = group_mask.repeat_interleave(base[0].out_features//groups, dim=-1)
    hidden = F.gelu(F.linear(x, base[0].weight, base[0].bias),
                    approximate=base[1].approximate)
    output = F.linear(hidden*unit_mask, base[2].weight, base[2].bias)
    sorted_scores = scores.gather(-1, order)
    margin = sorted_scores[..., active-1]-sorted_scores[..., active] if active < groups else None
    return output, indices, weights, margin


def set_stable_router(m):
    with torch.no_grad():
        m.router.weight.copy_(sample(m.router.weight.shape, m.router.weight.dtype, 40043)*.01)
        m.router.bias.copy_(torch.arange(m.groups, dtype=m.router.bias.dtype)*.4)


class GroupedFFNTests(unittest.TestCase):
    def close(self, a, b, label, dtype):
        if a is None or b is None:
            self.assertIs(a,b)
            return
        error=float((a-b).abs().max()) if a.numel() else 0.0
        METRICS.append({'comparison':label,'dtype':str(dtype),'max_abs_error':error})
        atol,rtol=(2e-10,2e-10) if dtype==torch.float64 else (3e-5,3e-4)
        torch.testing.assert_close(a,b,atol=atol,rtol=rtol)

    def test_copied_weights_preserve_values_without_sharing(self):
        for dtype in (torch.float64,torch.float32):
            with self.subTest(dtype=dtype):
                base=source(dtype)
                m=GroupedCogFFN.from_sequential(base,groups=10,mode='dense')
                expected={'w1':base[0].weight,'b1':base[0].bias,'w2':base[2].weight,'b2':base[2].bias}
                flat=m.flat_parameters()
                for name,value in expected.items():
                    torch.testing.assert_close(flat[name],value,atol=0,rtol=0)
                    self.assertNotEqual(flat[name].untyped_storage().data_ptr(),value.untyped_storage().data_ptr())
                before={name:value.detach().clone() for name,value in expected.items()}
                with torch.no_grad():
                    m.w1.add_(1);m.b1.add_(1);m.w2.add_(1);m.b2.add_(1)
                for name,value in expected.items():
                    torch.testing.assert_close(value,before[name],atol=0,rtol=0)

    def test_native_size_dense_and_all_groups_forward_and_gradients(self):
        for dtype in (torch.float64,torch.float32):
            for mode in ('dense','all_groups'):
                with self.subTest(dtype=dtype,mode=mode):
                    base=source(dtype,d=64,ff=1690,out=64)
                    m=GroupedCogFFN.from_sequential(base,groups=10,mode=mode)
                    a=sample((2,3,64),dtype).requires_grad_();b=a.detach().clone().requires_grad_()
                    expected=base(a);got=m(b)
                    self.close(got,expected,f'{mode}/native/output',dtype)
                    objective(expected).backward();objective(got).backward()
                    self.close(b.grad,a.grad,f'{mode}/native/input_grad',dtype)
                    for name,ref in source_grads(base).items():
                        self.close(grouped_grads(m)[name],ref,f'{mode}/native/{name}_grad',dtype)
                    self.assertIsNone(m.router.weight.grad)
                    self.assertIsNone(m.router.bias.grad)

    def test_bias_free_and_tanh_gelu_preserved(self):
        for bias in (False,True):
            for mode in ('dense','all_groups'):
                with self.subTest(bias=bias,mode=mode):
                    base=source(bias=bias,approximate='tanh')
                    m=GroupedCogFFN.from_sequential(base,groups=10,mode=mode)
                    a=sample((3,7),torch.float64).requires_grad_();b=a.detach().clone().requires_grad_()
                    expected=base(a);got=m(b)
                    self.close(got,expected,f'{mode}/bias_{bias}/tanh_output',torch.float64)
                    objective(expected).backward();objective(got).backward()
                    self.close(b.grad,a.grad,f'{mode}/bias_{bias}/tanh_input_grad',torch.float64)
                    for name,ref in source_grads(base).items():
                        self.close(grouped_grads(m)[name],ref,f'{mode}/bias_{bias}/{name}_grad',torch.float64)

    def test_routed_masked_dense_oracle_forward_and_gradients(self):
        for dtype in (torch.float64,torch.float32):
            for active in (2,5):
                with self.subTest(dtype=dtype,active=active):
                    base=source(dtype,d=64,ff=1690,out=64)
                    m=GroupedCogFFN.from_sequential(base,groups=10,mode='routed',active_groups=active)
                    set_stable_router(m);router=copy.deepcopy(m.router)
                    a=sample((2,3,64),dtype).requires_grad_();b=a.detach().clone().requires_grad_()
                    expected,idx,coeff,margin=routed_dense_oracle(base,router,a,10,active)
                    self.assertGreater(float(margin.min()),.2)
                    got,routes=m(b,return_routes=True)
                    self.assertTrue(torch.equal(routes['indices'],idx))
                    self.close(routes['coefficients'],coeff,f'K{active}/routing_coefficients',dtype)
                    self.close(got,expected,f'K{active}/routed_output',dtype)
                    objective(expected).backward();objective(got).backward()
                    self.close(b.grad,a.grad,f'K{active}/routed_input_grad',dtype)
                    for name,ref in source_grads(base).items():
                        self.close(grouped_grads(m)[name],ref,f'K{active}/routed_{name}_grad',dtype)
                    self.close(m.router.weight.grad,router.weight.grad,f'K{active}/router_weight_grad',dtype)
                    self.close(m.router.bias.grad,router.bias.grad,f'K{active}/router_bias_grad',dtype)
                    self.assertGreater(float(m.router.weight.grad.norm()),1e-6)
                    self.assertGreater(float(m.router.bias.grad.norm()),1e-6)
                    selected=set(idx.flatten().tolist())
                    for group in set(range(10))-selected:
                        self.assertEqual(float(m.w1.grad[group].abs().max()),0)
                        self.assertEqual(float(m.w2.grad[group].abs().max()),0)
                        self.assertEqual(float(m.router.weight.grad[group].abs().max()),0)
                        self.assertEqual(float(m.router.bias.grad[group]),0)

    def test_routed_router_gradient_finite_difference_on_stable_support(self):
        m=GroupedCogFFN.from_sequential(source(),groups=10,mode='routed',active_groups=2)
        set_stable_router(m);x=sample((3,7),torch.float64)
        objective(m(x)).backward()
        parameter=m.router.bias;coordinate=9;analytic=float(parameter.grad[coordinate]);eps=1e-6
        original=float(parameter[coordinate]);reference=m.route_details(x)['indices'].clone()
        values=[]
        for shift in (eps,-eps):
            with torch.no_grad():parameter[coordinate]=original+shift
            self.assertTrue(torch.equal(reference,m.route_details(x)['indices']))
            values.append(float(objective(m(x))))
        with torch.no_grad():parameter[coordinate]=original
        numeric=(values[0]-values[1])/(2*eps)
        METRICS.append({'comparison':'stable_router_bias_finite_difference','analytic':analytic,'numeric':numeric,'absolute_error':abs(analytic-numeric)})
        self.assertAlmostEqual(analytic,numeric,delta=2e-8)

    def test_only_selected_token_group_projections_execute(self):
        base=source();m=GroupedCogFFN.from_sequential(base,groups=10,mode='routed',active_groups=2)
        set_stable_router(m);x=sample((2,3,7),torch.float64)
        calls=[];original=F.linear
        def traced(inp,weight,bias=None):
            calls.append((tuple(inp.shape),tuple(weight.shape)))
            return original(inp,weight,bias)
        with mock.patch.object(F,'linear',side_effect=traced):
            m(x)
        first=[a for a,w in calls if w==(3,7)]
        second=[a for a,w in calls if w==(5,3)]
        self.assertEqual(sum(shape[0] for shape in first),6*2)
        self.assertEqual(sum(shape[0] for shape in second),6*2)
        self.assertEqual(len(first),2);self.assertEqual(len(second),2)
        self.assertNotIn((30,7),[w for _,w in calls])
        self.assertNotIn((5,30),[w for _,w in calls])
        METRICS.append({'comparison':'selected_projection_dispatch','input_tokens':6,'active_groups':2,
                        'first_projection_token_group_rows':sum(a[0] for a in first),
                        'second_projection_token_group_rows':sum(a[0] for a in second)})

    def test_dense_modes_do_not_call_router_and_add_bias_once(self):
        for mode in ('dense','all_groups'):
            with self.subTest(mode=mode):
                base=source()
                with torch.no_grad():
                    base[0].weight.zero_();base[0].bias.zero_();base[2].bias.fill_(2.5)
                m=GroupedCogFFN.from_sequential(base,groups=10,mode=mode)
                def forbidden(*args):raise AssertionError('Dense mode called router')
                handle=m.router.register_forward_pre_hook(forbidden)
                try:
                    out,routes=m(sample((4,7),torch.float64),return_routes=True)
                finally:handle.remove()
                torch.testing.assert_close(out,torch.full_like(out,2.5),atol=0,rtol=0)
                self.assertIsNone(routes['indices']);self.assertIsNone(routes['coefficients'])

    def test_routed_bias_added_once_and_coefficient_sum(self):
        base=source()
        with torch.no_grad():
            base[0].weight.zero_();base[0].bias.zero_();base[2].bias.fill_(2.5)
        for active in (2,5,10):
            with self.subTest(active=active):
                m=GroupedCogFFN.from_sequential(base,groups=10,mode='routed',active_groups=active)
                out,routes=m(sample((4,7),torch.float64),return_routes=True)
                torch.testing.assert_close(out,torch.full_like(out,2.5),atol=0,rtol=0)
                torch.testing.assert_close(routes['coefficients'].sum(-1),torch.full((4,),10.,dtype=torch.float64),atol=1e-12,rtol=1e-12)

    def test_k1_and_invalid_configs_rejected(self):
        for active in (1,0,11,True,2.5):
            with self.subTest(active=active):
                with self.assertRaises(ValueError):
                    GroupedCogFFN.from_sequential(source(),groups=10,mode='routed',active_groups=active)
        m=GroupedCogFFN.from_sequential(source(),groups=10,mode='routed',active_groups=2)
        m.active_groups=1
        with self.assertRaises(ValueError):m(sample((1,7),torch.float64))
        with self.assertRaises(ValueError):GroupedCogFFN.from_sequential(source(ff=31),groups=10)
        with self.assertRaises(ValueError):GroupedCogFFN.from_sequential(source(),groups=10,mode='typo')

    def test_shapes_noncontiguous_inputs_and_state_dict_roundtrip(self):
        for mode in ('dense','all_groups','routed'):
            for shape in ((7,),(2,7),(2,3,7),(0,7),(2,0,7)):
                with self.subTest(mode=mode,shape=shape):
                    base=source();m=GroupedCogFFN.from_sequential(base,groups=10,mode=mode,active_groups=5)
                    x=sample(shape,torch.float64);out,routes=m(x,return_routes=True)
                    self.assertEqual(tuple(out.shape),(*shape[:-1],5))
                    if mode=='routed':self.assertEqual(tuple(routes['indices'].shape),(*shape[:-1],5))
                    buffer=io.BytesIO();torch.save(m.state_dict(),buffer);buffer.seek(0)
                    fresh=GroupedCogFFN.from_sequential(base,groups=10,mode=mode,active_groups=5,router_seed=999)
                    fresh.load_state_dict(torch.load(buffer,weights_only=True),strict=True)
                    torch.testing.assert_close(fresh(x),out,atol=0,rtol=0)
            m=GroupedCogFFN.from_sequential(source(),groups=10,mode=mode,active_groups=5)
            x=sample((3,2,7),torch.float64).transpose(0,1)
            self.assertFalse(x.is_contiguous())
            torch.testing.assert_close(m(x),m(x.contiguous()),atol=0,rtol=0)

    def test_rng_dtype_training_and_requires_grad_preservation(self):
        base=source();base.eval();base[0].weight.requires_grad_(False)
        before=torch.get_rng_state().clone()
        m=GroupedCogFFN.from_sequential(base,groups=10,router_seed=417)
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        self.assertFalse(m.training);self.assertFalse(m.w1.requires_grad)
        self.assertTrue(m.w2.requires_grad);self.assertEqual(m.router.weight.dtype,torch.float64)
        self.assertEqual(m.w1.device,base[0].weight.device)


class RecordingResult(unittest.TextTestResult):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.records=[];self.starts={}
    def startTest(self,test):
        self.starts[test.id()]=time.perf_counter();super().startTest(test)
    def addSuccess(self,test):
        self.records.append({'test':test.id(),'status':'passed','seconds':time.perf_counter()-self.starts[test.id()]});super().addSuccess(test)
    def addFailure(self,test,err):
        self.records.append({'test':test.id(),'status':'failed','detail':self._exc_info_to_string(err,test)});super().addFailure(test,err)
    def addError(self,test,err):
        self.records.append({'test':test.id(),'status':'error','detail':self._exc_info_to_string(err,test)});super().addError(test,err)
    def addSubTest(self,test,subtest,err):
        if err is not None:self.records.append({'test':subtest.id(),'status':'subtest_failed','detail':self._exc_info_to_string(err,test)})
        super().addSubTest(test,subtest,err)


if __name__=='__main__':
    torch.set_num_threads(1)
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(GroupedFFNTests)
    result=unittest.TextTestRunner(verbosity=2,resultclass=RecordingResult).run(suite)
    report={'scope':'Independent CPU engineering checks of copied FFN operations and gradients. No language training, trained-checkpoint evaluation, benchmark, or speed/quality claim.',
            'torch_version':torch.__version__,'module_sha256':hashlib.sha256((HERE/'grouped_ffn.py').read_bytes()).hexdigest(),
            'test_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),
            'all_passed':result.wasSuccessful(),'test_records':result.records,'numerical_checks':METRICS,
            'caveats':['The source FFNs use deterministic random weights, including actual COG dimensions 64-1690-64; no archived trained model is loaded.',
                       'Routed gradients are compared only where the selected support has a nonzero margin; no derivative across a top-k boundary is claimed.',
                       'FP32/FP64 CPU only. CUDA, mixed precision, compiled kernels and complete-model integration are not covered.',
                       'State-dict restore requires the caller to reconstruct the same architectural configuration; module mode and active-group count are not checkpoint tensors.',
                       'Selected-operation tracing verifies which affine calls execute, not wall-clock speed or hardware efficiency.',
                       'Routed G-times-selected-softmax coefficients differ from the earlier fixed G/K proposal; K=G routed mode is not generally the dense function. Dense and all_groups are the exact controls.']}
    (HERE/'test_results.json').write_text(json.dumps(report,indent=2)+'\n')
    sys.exit(0 if result.wasSuccessful() else 1)
