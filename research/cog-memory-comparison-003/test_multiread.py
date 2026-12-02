"""Independent serial oracle and gradient checks for the shared-write reader."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import unittest

import torch
from torch.nn import functional as F

from multiread import delta_multi, soft_slot_reads

HERE=Path(__file__).resolve().parent
REFERENCE=next(p for p in (HERE.parent/'cog040_native_sparse_impl',HERE.parent/'cog-native-sparse-001') if p.is_dir())
SOURCE=REFERENCE/'reference/cog040_lr_bridge/model.py'
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()=='eaf5ae7973957bc68330fe754a8aa6cdb1199189413fee6995aa749f809e75c8'
spec=importlib.util.spec_from_file_location('multiread_original_cog',SOURCE)
original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
RECORDS=[]


def serial(k,v,q,beta,state):
    current=state;out=[]
    for t in range(k.shape[1]):
        key=k[:,t];error=v[:,t]-torch.bmm(key[:,None,:],current).squeeze(1)
        current=current+beta[:,t,None,None]*key[:,:,None]*error[:,None,:]
        out.append(torch.bmm(q[:,t],current))
    return torch.stack(out,1),current


def inputs(time,queries,dtype,seed=40043,batch=2):
    g=torch.Generator().manual_seed(seed+time+queries)
    rand=lambda *shape:torch.randn(shape,generator=g,dtype=dtype)
    return (F.normalize(rand(batch,time,24),dim=-1),rand(batch,time,32)*.3,
            F.normalize(rand(batch,time,queries,24),dim=-1),
            torch.sigmoid(rand(batch,time))*.8,rand(batch,24,32)*.1)


def cloned_grad(args):
    return tuple(a.detach().clone().requires_grad_(True) for a in args)


class MultiReadTests(unittest.TestCase):
    def test_chunked_matches_independent_serial_and_gradients(self):
        for dtype in [torch.float64,torch.float32]:
            for time,queries,chunk in [(1,1,32),(1,3,32),(31,3,32),(32,3,32),
                                       (33,3,32),(65,4,32),(129,3,32),(65,3,7)]:
                with self.subTest(dtype=dtype,time=time,queries=queries,chunk=chunk):
                    args=inputs(time,queries,dtype)
                    actual_args=cloned_grad(args);oracle_args=cloned_grad(args)
                    actual,state=delta_multi(*actual_args,chunk=chunk)
                    expected,expected_state=serial(*oracle_args)
                    tol=2e-11 if dtype==torch.float64 else 2e-5
                    torch.testing.assert_close(actual,expected,rtol=tol,atol=tol)
                    torch.testing.assert_close(state,expected_state,rtol=tol,atol=tol)
                    gen=torch.Generator().manual_seed(422)
                    w=torch.randn(actual.shape,generator=gen,dtype=dtype)
                    ws=torch.randn(state.shape,generator=gen,dtype=dtype)
                    (actual*w).sum().add((state*ws).sum()).backward()
                    (expected*w).sum().add((expected_state*ws).sum()).backward()
                    errors={}
                    for name,a,b in zip(['keys','values','queries','beta','incoming_state'],actual_args,oracle_args):
                        torch.testing.assert_close(a.grad,b.grad,rtol=tol*10,atol=tol*10)
                        errors[name]=float((a.grad-b.grad).abs().max())
                    RECORDS.append({'kind':'serial_and_gradients','dtype':str(dtype),'time':time,'queries':queries,'chunk':chunk,
                        'max_output_error':float((actual-expected).detach().abs().max()),
                        'max_final_state_error':float((state-expected_state).detach().abs().max()),
                        'max_gradient_errors':errors})

    def test_source_single_query_compatibility_and_query_independent_write(self):
        for dtype in [torch.float64,torch.float32]:
            k,v,q,beta,state=inputs(97,4,dtype)
            actual,new_state=delta_multi(k,v,q,beta,state)
            source,source_state=original.delta(k,v,q[:,:,0],beta,state)
            tol=1e-12 if dtype==torch.float64 else 3e-6
            torch.testing.assert_close(actual[:,:,0],source,rtol=tol,atol=tol)
            self.assertTrue(torch.equal(new_state,source_state))
            one,one_state=delta_multi(k,v,q[:,:,:1],beta,state)
            _,changed_state=delta_multi(k,v,torch.flip(q,[2])*3,beta,state)
            self.assertTrue(torch.equal(new_state,one_state))
            self.assertTrue(torch.equal(new_state,changed_state))
            RECORDS.append({'kind':'source_compatibility','dtype':str(dtype),
                'source_read_max_error':float((actual[:,:,0]-source).abs().max()),
                'state_exactly_source':True,'state_independent_of_queries':True})

    def test_singleton_stream_and_future_perturbation(self):
        for dtype in [torch.float64,torch.float32]:
            k,v,q,beta,state=inputs(67,3,dtype)
            actual,final=delta_multi(k,v,q,beta,state)
            current=state;pieces=[]
            for t in range(k.shape[1]):
                out,current=delta_multi(k[:,t:t+1],v[:,t:t+1],q[:,t:t+1],beta[:,t:t+1],current)
                pieces.append(out)
            stream=torch.cat(pieces,1)
            tol=3e-12 if dtype==torch.float64 else 2e-5
            torch.testing.assert_close(actual,stream,rtol=tol,atol=tol)
            torch.testing.assert_close(final,current,rtol=tol,atol=tol)
            changed=[a.clone() for a in (k,v,q,beta)]
            for a in changed:a[:,35:]*=-2
            future,_=delta_multi(*changed,state)
            torch.testing.assert_close(actual[:,:35],future[:,:35],rtol=tol,atol=tol)
            RECORDS.append({'kind':'stream_and_causality','dtype':str(dtype),
                'stream_output_error':float((actual-stream).abs().max()),
                'stream_state_error':float((final-current).abs().max()),
                'future_prefix_error':float((actual[:,:35]-future[:,:35]).abs().max())})

    def test_gradcheck_independent_finite_differences(self):
        # Native address/value dimensions, short time count to make finite
        # differences tractable; separate long tests cover the chunk boundaries.
        args=cloned_grad(inputs(2,2,torch.float64,batch=1))
        self.assertTrue(torch.autograd.gradcheck(lambda *a:delta_multi(*a),args,
                        eps=1e-6,atol=2e-6,rtol=2e-4,fast_mode=True))
        RECORDS.append({'kind':'gradcheck','passed':True})

    def test_no_per_token_associative_state_saved(self):
        args=cloned_grad(inputs(129,3,torch.float32))
        shapes=[]
        def pack(t):shapes.append(tuple(t.shape));return t
        with torch.autograd.graph.saved_tensors_hooks(pack,lambda t:t):
            y,s=delta_multi(*args)
        self.assertNotIn((2,129,24,32),shapes)
        self.assertNotIn((2,32,24,32),shapes)
        (y.square().sum()+s.square().sum()).backward()
        RECORDS.append({'kind':'saved_shapes','full_per_token_matrix_absent':True,
                        'unique_saved_shapes':[list(shape) for shape in sorted(set(shapes))]})

    def test_soft_slot_reads_values_and_gradients(self):
        g=torch.Generator().manual_seed(421)
        slots=torch.randn(2,33,8,8,generator=g,dtype=torch.float64,requires_grad=True)
        weights=torch.softmax(torch.randn(2,33,2,8,generator=g,dtype=torch.float64),-1).requires_grad_(True)
        actual=soft_slot_reads(slots,weights)
        expected=torch.stack([sum(weights[:,:,j,s,None]*slots[:,:,s] for s in range(8)) for j in range(2)],dim=2)
        torch.testing.assert_close(actual,expected,atol=1e-13,rtol=1e-13)
        a=torch.autograd.grad(actual.square().sum(),(slots,weights),retain_graph=True)
        b=torch.autograd.grad(expected.square().sum(),(slots,weights))
        for aa,bb in zip(a,b):torch.testing.assert_close(aa,bb,atol=1e-12,rtol=1e-12)
        RECORDS.append({'kind':'soft_slot_reads','max_output_error':float((actual-expected).detach().abs().max()),
                        'max_gradient_error':max(float((aa-bb).abs().max()) for aa,bb in zip(a,b))})

    def test_empty_and_shape_validation(self):
        args=inputs(0,3,torch.float32)
        out,state=delta_multi(*args)
        self.assertEqual(tuple(out.shape),(2,0,3,32));self.assertIs(state,args[-1])
        with self.assertRaises(ValueError):delta_multi(*inputs(1,2,torch.float32),chunk=0)
        broken=list(inputs(3,2,torch.float32));broken[2]=broken[2][...,:23]
        with self.assertRaises(ValueError):delta_multi(*broken)
        with self.assertRaises(ValueError):soft_slot_reads(torch.empty(1,2,8,8),torch.empty(1,3,2,8))


if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(MultiReadTests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    report={'engineering_only':True,'scientific_fits':0,'torch':str(torch.__version__),
        'module_sha256':hashlib.sha256((HERE/'multiread.py').read_bytes()).hexdigest(),
        'test_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),
        'passed':result.wasSuccessful(),'records':RECORDS,
        'limits':['CPU checks only.','No model fit, language evaluation or speed claim.',
                  'No saved full per-token matrix was observed; this does not measure whole-process peak memory.',
                  'Soft slot reads require caller-provided causal slot histories.']}
    (HERE/'multiread_test_results.json').write_text(json.dumps(report,indent=2)+'\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)
