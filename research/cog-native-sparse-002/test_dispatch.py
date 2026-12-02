"""Engineering parity checks for selective singleton dispatch; no quality fit."""
from pathlib import Path
import hashlib
import json
import unittest

import torch
from torch import nn
from dispatch import GroupedCogFFN, OptimizedGroupedCogFFN

RECORDS=[]

class DispatchTests(unittest.TestCase):
    def test_native_dimension_forward_and_gradients(self):
        torch.set_num_threads(1)
        for dtype in (torch.float32, torch.float64):
            for n in (1,128):
                for k in (2,5):
                    for dispatch in ('singleton_bmm','singleton_linear'):
                        with self.subTest(dtype=dtype,n=n,k=k,dispatch=dispatch):
                            torch.manual_seed(442)
                            source=nn.Sequential(nn.Linear(64,1690),nn.GELU(),nn.Linear(1690,64)).to(dtype)
                            reference=GroupedCogFFN.from_sequential(source,mode='routed',active_groups=k,router_seed=401)
                            candidate=OptimizedGroupedCogFFN.from_sequential(source,mode='routed',active_groups=k,router_seed=401,dispatch=dispatch)
                            candidate.load_state_dict(reference.state_dict(),strict=True)
                            x=torch.randn(1,n,64,dtype=dtype,requires_grad=True)
                            xx=x.detach().clone().requires_grad_(True)
                            upstream=torch.randn(1,n,64,dtype=dtype)
                            y,routes=reference(x,return_routes=True)
                            yy,new_routes=candidate(xx,return_routes=True)
                            (y*upstream).sum().backward();(yy*upstream).sum().backward()
                            self.assertTrue(torch.equal(routes['indices'],new_routes['indices']))
                            self.assertTrue(torch.equal(routes['coefficients'],new_routes['coefficients']))
                            atol,rtol=(3e-5,2e-4) if dtype==torch.float32 else (2e-12,2e-11)
                            torch.testing.assert_close(yy,y,atol=atol,rtol=rtol)
                            torch.testing.assert_close(xx.grad,x.grad,atol=atol,rtol=rtol)
                            param_errors={}
                            for (name,p),(name2,q) in zip(reference.named_parameters(),candidate.named_parameters()):
                                self.assertEqual(name,name2)
                                torch.testing.assert_close(q.grad,p.grad,atol=atol,rtol=rtol,msg=name)
                                param_errors[name]=float((q.grad-p.grad).abs().max())
                            RECORDS.append(dict(dtype=str(dtype),n=n,k=k,dispatch=dispatch,
                                max_forward_error=float((yy-y).abs().max().detach()),
                                max_input_gradient_error=float((xx.grad-x.grad).abs().max()),
                                max_parameter_gradient_errors=param_errors))

    def test_shapes_modes_bias_and_serialization(self):
        torch.set_num_threads(1);torch.manual_seed(550)
        for bias in (False,True):
            for mode in ('routed','dense','all_groups'):
                source=nn.Sequential(nn.Linear(8,30,bias=bias),nn.GELU(approximate='tanh'),nn.Linear(30,7,bias=bias)).double()
                reference=GroupedCogFFN.from_sequential(source,groups=5,mode=mode,active_groups=2)
                for dispatch in ('reference','singleton_bmm','singleton_linear'):
                    candidate=OptimizedGroupedCogFFN.from_sequential(source,groups=5,mode=mode,active_groups=2,dispatch=dispatch)
                    candidate.load_state_dict(reference.state_dict(),strict=True)
                    for shape in ((8,),(1,8),(1,1,1,8),(0,8),(2,3,8)):
                        x=torch.randn(*shape,dtype=torch.float64)
                        with self.subTest(bias=bias,mode=mode,dispatch=dispatch,shape=shape):
                            torch.testing.assert_close(candidate(x),reference(x),atol=2e-12,rtol=2e-11)
        with self.assertRaises(ValueError):
            OptimizedGroupedCogFFN.from_sequential(source,groups=5,dispatch='invalid')

if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(DispatchTests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    output=dict(engineering_only=True,torch=str(torch.__version__),tests_run=result.testsRun,
                failures=len(result.failures),errors=len(result.errors),passed=result.wasSuccessful(),
                module_sha256=hashlib.sha256(Path(__file__).with_name('dispatch.py').read_bytes()).hexdigest(),
                parity_cases=RECORDS)
    Path(__file__).with_name('dispatch_test_results.json').write_text(json.dumps(output,indent=2)+'\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)
