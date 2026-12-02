"""Independent operation/gradient tests for the temporary readout comparator."""
from pathlib import Path
import copy,hashlib,json,unittest
import torch
from comparison import MemoryComparison

ROOT=Path(__file__).resolve().parent
RECORDS=[]

class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_shapes_queries_projection_and_zero_endpoint(self):
        for dtype in (torch.float32,torch.float64):
            for mode in ('pooled','linear','independent','pairs'):
                torch.manual_seed(400301)
                m=MemoryComparison(mode,dtype=dtype)
                u,r=torch.randn(2,3,64,dtype=dtype),torch.randn(2,3,64,dtype=dtype)
                c=m.context(u,r);q,p=m.queries(c)
                self.assertEqual(q.shape,(2,3,2,24));self.assertEqual(p.shape,(2,3,2,8))
                torch.testing.assert_close(q.norm(dim=-1),torch.ones(2,3,2,dtype=dtype))
                torch.testing.assert_close(p.sum(-1),torch.ones(2,3,2,dtype=dtype))
                a=torch.randn(2,3,2,32,dtype=dtype);s=torch.randn(2,3,2,8,dtype=dtype)
                b=m.assemble(a,s);self.assertEqual(b.shape,(2,3,4,32))
                self.assertTrue(torch.equal(b[...,:2,:],a))
                y=m.combine(b,c);self.assertTrue(torch.equal(y,torch.zeros_like(y)))
                RECORDS.append(dict(check='zero_endpoint_and_shapes',mode=mode,dtype=str(dtype),exact=True))

    def test_initial_gradient_block_and_later_access(self):
        for mode in ('pooled','linear','independent','pairs'):
            torch.manual_seed(400302)
            m=MemoryComparison(mode,dtype=torch.float64)
            u=torch.randn(2,3,64,dtype=torch.float64,requires_grad=True)
            r=torch.randn(2,3,64,dtype=torch.float64,requires_grad=True)
            bank=torch.randn(2,3,24,32,dtype=torch.float64)
            slots=torch.randn(2,3,8,8,dtype=torch.float64)
            upstream=torch.randn(2,3,64,dtype=torch.float64)
            def run():
                c=m.context(u,r);q,p=m.queries(c)
                a=torch.einsum('btja,btad->btjd',q,bank)
                s=torch.einsum('btjs,btsd->btjd',p,slots)
                return m.combine(m.assemble(a,s),c)
            (run()*upstream).sum().backward()
            self.assertGreater(float(m.read_out.weight.grad.norm()),0)
            if m.relation_out is not None:self.assertGreater(float(m.relation_out.weight.grad.norm()),0)
            latent_zero=[]
            for name,p in m.named_parameters():
                if name.startswith(('read_out.','relation_out.')):continue
                if p.grad is not None:
                    self.assertTrue(torch.equal(p.grad,torch.zeros_like(p.grad)),name)
                    latent_zero.append(name)
            self.assertTrue(torch.equal(u.grad,torch.zeros_like(u.grad)))
            self.assertTrue(torch.equal(r.grad,torch.zeros_like(r.grad)))
            # Engineering perturbation of endpoint maps, not an optimizer step.
            with torch.no_grad():
                m.read_out.weight.normal_(0,.01)
                if m.relation_out is not None:m.relation_out.weight.normal_(0,.01)
            m.zero_grad(set_to_none=True);u.grad=None;r.grad=None
            (run()*upstream).sum().backward()
            for name in ('assoc_query.weight','slot_query.weight','slot_projection.weight','context_net.0.weight'):
                grad=dict(m.named_parameters())[name].grad
                self.assertTrue(torch.isfinite(grad).all());self.assertGreater(float(grad.norm()),0,name)
            RECORDS.append(dict(check='zero_head_gradient_staging',mode=mode,latent_zero_parameters=latent_zero,
                                output_head_gradients_nonzero=True,latent_gradients_after_manual_head_perturbation=True,
                                optimizer_updates=0))

    def test_order_difference_product_and_sparse_pair_execution(self):
        torch.manual_seed(400303)
        for pairs,count in [('all',12),('cycle',4)]:
            m=MemoryComparison('pairs',pairs,dtype=torch.float64)
            table=torch.randn(2,3,4,32,dtype=torch.float64)
            c=torch.randn(2,3,32,dtype=torch.float64)
            feature=m.pair_features(table,c)
            self.assertEqual(feature.shape,(2,3,count,168))
            i,j=m.edge_index.unbind(-1);a=table.index_select(-2,i);b=table.index_select(-2,j)
            self.assertTrue(torch.equal(feature[...,:32],a))
            self.assertTrue(torch.equal(feature[...,32:64],b))
            self.assertTrue(torch.equal(feature[...,64:96],a-b))
            self.assertTrue(torch.equal(feature[...,96:128],a*b))
            self.assertTrue(torch.equal(feature[...,128:160],c.unsqueeze(-2).expand(2,3,count,32)))
            self.assertTrue(torch.equal(feature[...,160:164],m.tags[i].expand(2,3,count,4)))
            self.assertTrue(torch.equal(feature[...,164:],m.tags[j].expand(2,3,count,4)))
            calls=[]
            hook=m.relation_net[0].register_forward_hook(lambda layer,args,out:calls.append(tuple(args[0].shape)))
            e=m.relationship_vectors(table,c);hook.remove()
            self.assertEqual(calls,[(2,3,count,168)])
            if pairs=='all':
                index01=next(n for n,x in enumerate(m.edge_index.tolist()) if x==[0,1])
                index10=next(n for n,x in enumerate(m.edge_index.tolist()) if x==[1,0])
                self.assertFalse(torch.equal(e[...,index01,:],e[...,index10,:]))
            RECORDS.append(dict(check='ordered_features_and_preselected_pairs',pair_set=pairs,
                                pair_count=count,relation_first_linear_input_shapes=calls))

    def test_independent_rows_do_not_mix_before_aggregation(self):
        torch.manual_seed(400304)
        m=MemoryComparison('independent',dtype=torch.float64)
        table=torch.randn(2,4,32,dtype=torch.float64);c=torch.randn(2,32,dtype=torch.float64)
        ref=m.relationship_vectors(table,c)
        altered=table.clone();altered[:,1]+=torch.randn(2,32,dtype=torch.float64)
        changed=m.relationship_vectors(altered,c)
        for row in (0,2,3):self.assertTrue(torch.equal(ref[:,row],changed[:,row]))
        self.assertFalse(torch.equal(ref[:,1],changed[:,1]))
        RECORDS.append(dict(check='rowwise_control_independence',passed=True))

    def test_differentiable_pair_combine_and_serialization(self):
        torch.manual_seed(400305)
        for pairs in ('all','cycle'):
            m=MemoryComparison('pairs',pairs,dtype=torch.float64)
            with torch.no_grad():m.read_out.weight.normal_(0,.01);m.relation_out.weight.normal_(0,.01)
            b=torch.randn(1,4,32,dtype=torch.float64,requires_grad=True)
            c=torch.randn(1,32,dtype=torch.float64,requires_grad=True)
            self.assertTrue(torch.autograd.gradcheck(m.combine,(b,c),eps=1e-6,atol=1e-5,rtol=1e-3))
            n=MemoryComparison('pairs',pairs,dtype=torch.float64);n.load_state_dict(m.state_dict(),strict=True)
            self.assertTrue(torch.equal(m.combine(b,c),n.combine(b,c)))
            RECORDS.append(dict(check='combine_gradcheck_and_state_dict',pair_set=pairs,passed=True))

    def test_parameter_counts_and_empty_shapes(self):
        counts={}
        for mode in ('pooled','linear','independent','pairs'):
            m=MemoryComparison(mode)
            counts[mode]=sum(p.numel() for p in m.parameters())
            b=torch.empty(0,4,32);c=torch.empty(0,32)
            self.assertEqual(m.combine(b,c).shape,(0,64))
            # Independent hand accounting: context 4128, query heads 1584+528,
            # slot projection256, tags16 only for nonlinear modes, raw projection
            # 2048 or8192; nonlinear
            # branch: inputLinear(n*32+32), final1056, output2048.
            common=4128+1584+528+256+(16 if mode in ('independent','pairs') else 0)
            expected=common+(2048 if mode=='pooled' else 8192)
            if mode in ('independent','pairs'):
                expected+=(68 if mode=='independent' else 168)*32+32+1056+2048
            self.assertEqual(counts[mode],expected)
        RECORDS.append(dict(check='parameter_counts_per_block',counts=counts))

if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(ComparisonTests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    report=dict(engineering_only=True,scientific_fits=0,optimizer_updates=0,torch=str(torch.__version__),
                tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),
                passed=result.wasSuccessful(),module_sha256=hashlib.sha256((ROOT/'comparison.py').read_bytes()).hexdigest(),
                test_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),records=RECORDS)
    (ROOT/'comparison_test_results.json').write_text(json.dumps(report,indent=2)+'\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)
