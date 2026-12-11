"""Engineering checks only. No synthetic quality claim."""
import io
import copy
import unittest
import torch
from model import Model, Config, build, count, state_bytes, GQA, MODES

torch.set_num_threads(1)
class Tests(unittest.TestCase):
    def config(self,mode):
        return Config(mode,32,4,4,2,48,block=4,recent=1,archive=3,topk=2)
    def sample(self):
        return torch.arange(39).view(1,-1).repeat(2,1)%256
    def test_counts(self):
        for mode in MODES:
            m=build(mode)
            self.assertLess(abs(count(m)-17_000_000)/17_000_000,.002)
            self.assertEqual(m.kinds.count("A"),12 if mode.startswith("gqa") else 0 if mode=="native" else 3)
    def test_causality_and_streaming(self):
        for mode in MODES:
            with self.subTest(mode=mode), torch.no_grad():
                torch.manual_seed(17)
                m=Model(self.config(mode)).eval()
                x=self.sample()
                y,s=m(x,carry=True)
                changed=x.clone();changed[:,23:]=255
                torch.testing.assert_close(y[:,:23],m(changed)[:,:23],atol=2e-5,rtol=2e-5)
                outputs=[];state=None
                for chunk in x.split([3,1,7,8,1,19],1):
                    out,state=m(chunk,state,True);outputs.append(out)
                torch.testing.assert_close(y,torch.cat(outputs,1),atol=3e-5,rtol=3e-5)
                self.assertEqual(state_bytes(s),state_bytes(state))
    def test_restore(self):
        for mode in ("hybrid_full","hybrid_local","hybrid_assisted","hybrid_fifo"):
            with self.subTest(mode=mode),torch.no_grad():
                m=Model(self.config(mode)).eval()
                x=self.sample()
                _,s=m(x[:,:23],carry=True)
                buf=io.BytesIO();torch.save({"weights":m.state_dict(),"state":s},buf);buf.seek(0)
                restored=torch.load(buf,weights_only=True)
                m2=Model(self.config(mode)).eval();m2.load_state_dict(restored["weights"])
                torch.testing.assert_close(m(x[:,23:],s,True)[0],m2(x[:,23:],restored["state"],True)[0],atol=0,rtol=0)
    def test_bounded_state(self):
        for mode in ("hybrid_local","hybrid_assisted","hybrid_fifo"):
            with self.subTest(mode=mode),torch.no_grad():
                m=Model(self.config(mode)).eval()
                x=self.sample()
                _,s=m(x,carry=True)
                _,s2=m(x.repeat(1,4),s,True)
                # Same phase is required for exact retained-byte comparison.
                self.assertEqual(state_bytes(s),state_bytes(s2))
                a=s2[0][-1]
                self.assertLessEqual(len(a["recent"]),1)
                self.assertLessEqual(len(a["bank"]),3)
                self.assertEqual(a["pos"],195)
    def test_backward_and_router_gradient(self):
        torch.manual_seed(17)
        m=Model(self.config("hybrid_assisted"))
        x=self.sample(); y=m(x[:,:-1])
        loss=torch.nn.functional.cross_entropy(y.flatten(0,1),x[:,1:].flatten())
        loss.backward()
        for p in m.parameters():
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())
        self.assertGreater(m.blocks[-1].gate.weight.grad.abs().sum().item(),0)
    def test_no_archive_equal_local(self):
        torch.manual_seed(4)
        a=GQA(32,48,4,2,"local",block=4,recent=2)
        b=GQA(32,48,4,2,"assisted",block=4,recent=2)
        b.load_state_dict(a.state_dict(),strict=False)
        x=torch.randn(2,9,32)
        torch.testing.assert_close(a(x)[0],b(x)[0],atol=0,rtol=0)
    def test_archive_selection_changes_output(self):
        torch.manual_seed(17)
        a=GQA(32,48,4,2,"assisted",block=4,recent=1,archive=3,topk=1).eval()
        x=torch.randn(2,29,32)
        with torch.no_grad():
            _,s=a(x[:,:24])
            y,_=a(x[:,24:],s)
            altered=dict(s)
            altered["bank"]=tuple((k,torch.zeros_like(v),summary) for k,v,summary in s["bank"])
            z,_=a(x[:,24:],altered)
            self.assertGreater((y-z).abs().max().item(),1e-6)

    def test_grouped_recall_oracle(self):
        for mode in ("assisted","fifo"):
            with self.subTest(mode=mode):
                torch.manual_seed(21)
                a=GQA(48,64,6,2,mode,block=4,recent=1,archive=3,topk=2)
                b=copy.deepcopy(a)
                b.recall_attention=b.recall_attention_oracle
                x=torch.randn(2,43,48,requires_grad=True)
                xx=x.detach().clone().requires_grad_(True)
                y,_=a(x);z,_=b(xx)
                torch.testing.assert_close(y,z,atol=2e-5,rtol=2e-5)
                y.square().mean().backward();z.square().mean().backward()
                torch.testing.assert_close(x.grad,xx.grad,atol=2e-6,rtol=2e-5)
                for (n,p),(nn,q) in zip(a.named_parameters(),b.named_parameters()):
                    self.assertEqual(n,nn)
                    torch.testing.assert_close(p.grad,q.grad,atol=2e-6,rtol=2e-5)
                with torch.no_grad():
                    a.eval();b.eval()
                    _,sa=a(x[:,:23]);_,sb=b(x[:,:23])
                    for i in range(23,43):
                        ya,sa=a(x[:,i:i+1],sa);yb,sb=b(x[:,i:i+1],sb)
                        torch.testing.assert_close(ya,yb,atol=2e-5,rtol=2e-5)

if __name__=="__main__": unittest.main(verbosity=2)
