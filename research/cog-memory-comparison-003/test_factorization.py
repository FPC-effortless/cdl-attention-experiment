"""Opened-head equivalence and gradient checks for relation-linear factorization."""
from pathlib import Path
import copy,hashlib,json,unittest
import torch
from comparison import MemoryComparison

ROOT=Path(__file__).resolve().parent
RECORDS=[]

class FactorizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_projection_vectors_outputs_and_all_gradients(self):
        for dtype in (torch.float32,torch.float64):
            for pair_set in ('all','cycle'):
                torch.manual_seed(400350)
                reference=MemoryComparison('pairs',pair_set,dtype=dtype)
                with torch.no_grad():
                    reference.read_out.weight.normal_(0,.05)
                    reference.relation_out.weight.normal_(0,.05)
                factored=copy.deepcopy(reference);factored.projection='factorized'
                u0=torch.randn(2,3,64,dtype=dtype)
                r0=torch.randn(2,3,64,dtype=dtype)
                bank=torch.randn(2,3,24,32,dtype=dtype)
                slots=torch.randn(2,3,8,8,dtype=dtype)
                upstream=torch.randn(2,3,64,dtype=dtype)
                runs=[]
                for m in (reference,factored):
                    u=u0.clone().requires_grad_(True);r=r0.clone().requires_grad_(True)
                    c=m.context(u,r);q,p=m.queries(c)
                    assoc=torch.einsum('btja,btad->btjd',q,bank)
                    slot=torch.einsum('btjs,btsd->btjd',p,slots)
                    table=m.assemble(assoc,slot)
                    pre=(m.relation_net[0](m.pair_features(table,c)) if m.projection=='concatenated'
                         else m.factorized_pair_projection(table,c))
                    vectors=m.relationship_vectors(table,c)
                    y=m.combine(table,c)
                    (y*upstream).sum().backward()
                    runs.append(dict(pre=pre.detach(),vectors=vectors.detach(),y=y.detach(),
                                     u_grad=u.grad,r_grad=r.grad,
                                     params={n:p.grad.detach().clone() for n,p in m.named_parameters()}))
                atol,rtol=(2e-5,2e-4) if dtype==torch.float32 else (2e-12,2e-11)
                errors={}
                for name in ('pre','vectors','y','u_grad','r_grad'):
                    torch.testing.assert_close(runs[0][name],runs[1][name],atol=atol,rtol=rtol,msg=name)
                    errors[name]=float((runs[0][name]-runs[1][name]).abs().max())
                param_errors={}
                for name,grad in runs[0]['params'].items():
                    torch.testing.assert_close(grad,runs[1]['params'][name],atol=atol,rtol=rtol,msg=name)
                    param_errors[name]=float((grad-runs[1]['params'][name]).abs().max())
                self.assertEqual(reference.state_dict().keys(),factored.state_dict().keys())
                self.assertTrue(all(torch.equal(reference.state_dict()[n],factored.state_dict()[n]) for n in reference.state_dict()))
                RECORDS.append(dict(dtype=str(dtype),pair_set=pair_set,errors=errors,parameter_gradient_errors=param_errors,
                                    identical_parameter_and_state_layout=True))

    def test_factorized_does_not_construct_concatenated_pair_features(self):
        for pair_set in ('all','cycle'):
            torch.manual_seed(400351)
            m=MemoryComparison('pairs',pair_set,projection='factorized')
            with torch.no_grad():m.relation_out.weight.normal_(0,.05)
            def forbidden(*args,**kwargs):raise AssertionError('concatenated pair features were evaluated')
            m.pair_features=forbidden
            table=torch.randn(2,3,4,32);c=torch.randn(2,3,32)
            self.assertEqual(m.combine(table,c).shape,(2,3,64))
            RECORDS.append(dict(check='no_concatenated_features',pair_set=pair_set,passed=True))

    def test_other_modes_ignore_factorization_and_zero_endpoint(self):
        for mode in ('pooled','linear','independent','pairs'):
            torch.manual_seed(400352)
            m=MemoryComparison(mode,projection='factorized')
            table=torch.randn(2,4,32);c=torch.randn(2,32)
            y=m.combine(table,c)
            self.assertTrue(torch.equal(y,torch.zeros_like(y)))
            if mode!='pairs':
                with torch.no_grad():
                    m.read_out.weight.normal_(0,.05)
                    if m.relation_out is not None:m.relation_out.weight.normal_(0,.05)
                reference=copy.deepcopy(m);reference.projection='concatenated'
                self.assertTrue(torch.equal(reference.combine(table,c),m.combine(table,c)))
            RECORDS.append(dict(check='mode_scope_and_zero_endpoint',mode=mode,passed=True))

if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(FactorizationTests))
    report=dict(engineering_only=True,scientific_fits=0,optimizer_updates=0,torch=str(torch.__version__),
                tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),
                passed=result.wasSuccessful(),module_sha256=hashlib.sha256((ROOT/'comparison.py').read_bytes()).hexdigest(),
                test_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),records=RECORDS)
    (ROOT/'factorization_test_results.json').write_text(json.dumps(report,indent=2)+'\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)
