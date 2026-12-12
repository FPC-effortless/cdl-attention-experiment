"""Engineering checks only. No synthetic quality claim."""
import io
import math
import copy
import contextlib
import json
import sys
import tempfile
from pathlib import Path
from unittest import mock
import unittest
import torch
from model import Model, Config, build, count, state_bytes, GQA, MODES, P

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
    def test_attention_frontend_has_no_dead_parameters(self):
        torch.manual_seed(17)
        model = Model(self.config("gqa_frontend"))
        ref = P.Local(model.cfg.d)
        active = {n: p for n,p in ref.state_dict().items()
                  if not n.startswith(("keyhead.", "valhead."))}
        model.local.load_state_dict(active, strict=True)
        x = self.sample()
        with torch.no_grad():
            a, last, _ = ref(x, model.emb)
            b, own_last, _ = model.local(x, model.emb)
            torch.testing.assert_close(a, b, rtol=0, atol=0)
            torch.testing.assert_close(last, own_last, rtol=0, atol=0)
        F = torch.nn.functional
        z = model(x[:, :-1])
        F.cross_entropy(z.flatten(0, 1),x[:, 1:].flatten()).backward()
        self.assertFalse(any(n.startswith(("local.keyhead.", "local.valhead."))
                             for n, _ in model.named_parameters()))
        for n, p in model.named_parameters():
            self.assertIsNotNone(p.grad,n)
            self.assertTrue(torch.isfinite(p.grad).all(),n)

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

    def test_trainer_resume_exact(self):
        # Engineering fixture only: compare uninterrupted and resumed optimizer updates.
        import train
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
            root=Path(td)
            for split,text in (("train","The quick brown fox jumps over the lazy dog. "*5),("validation","A separate document checks validation isolation. "*5)):
                (root/(split+".jsonl")).write_text(json.dumps({"text":text})+"\n")
            args=["train.py","--train",str(root/"train.jsonl"),"--valid",str(root/"validation.jsonl"),"--mode","gqa","--device","cpu","--context","16","--batch","2","--target-bytes","128","--eval-every","1","--eval-batches","1","--profile-lengths","16","--decode","2","--target-params","100000","--width","32","--depth","4","--heads","4","--kv-heads","2"]
            def invoke(name,resume=False):
                with mock.patch.object(sys,"argv",args+["--out",str(root/name)]+(["--resume"] if resume else [])):
                    train.main()
            invoke("continuous")
            original=train.atomic_save
            def interrupt(obj,path):
                original(obj,path)
                raise InterruptedError("simulated interruption after durable checkpoint")
            with mock.patch.object(train,"atomic_save",side_effect=interrupt):
                with self.assertRaises(InterruptedError):invoke("interrupted")
            invoke("interrupted",True)
            a=torch.load(root/"continuous/checkpoint.pt",weights_only=True)
            b=torch.load(root/"interrupted/checkpoint.pt",weights_only=True)
            def eq(x,y):
                if isinstance(x,torch.Tensor):torch.testing.assert_close(x,y,atol=0,rtol=0)
                elif isinstance(x,dict):
                    self.assertEqual(x.keys(),y.keys())
                    for k in x:eq(x[k],y[k])
                elif isinstance(x,(list,tuple)):
                    self.assertEqual(len(x),len(y))
                    for xx,yy in zip(x,y):eq(xx,yy)
                else:self.assertEqual(x,y)
            for k in ("model","optimizer","rng","torch_rng","step","seen","config"):eq(a[k],b[k])
            rows=[json.loads(line) for line in (root/"interrupted/metrics.jsonl").read_text().splitlines()]
            self.assertEqual([row["step"] for row in rows],[1,2,3,4])

    def test_near_tie_continuous_recall(self):
        from model import recall_prior
        # Engineering counterexample: radically different payloads with nearly tied scores.
        def output(eps):
            score=torch.tensor([[[2.,1.+eps,1.-eps]]],requires_grad=True)
            ids=score.topk(2,dim=-1).indices
            prior=recall_prior(score,ids)
            value=torch.tensor([[[1.,100.,-100.]]]).gather(-1,ids)
            weights=prior.exp()
            y=(weights*value).sum()/(1+weights.sum())
            y.backward()
            self.assertTrue(torch.isfinite(score.grad).all())
            return y.item()
        self.assertLess(abs(output(1e-7)-output(-1e-7)),1e-5)
        output(0.)
        score=torch.tensor([[[2.,1.,0.]]])
        ids=score.topk(2,dim=-1).indices
        torch.testing.assert_close(recall_prior(score,ids),score.log_softmax(-1).gather(-1,ids)+math.log(3))

    def test_explicit_hard_router_matched_initialization(self):
        a=build("hybrid_assisted",seed=29)
        b=build("hybrid_assisted_hard",seed=29)
        self.assertEqual(count(a),count(b))
        for name,tensor in a.state_dict().items():
            torch.testing.assert_close(tensor,b.state_dict()[name],atol=0,rtol=0)
        for block in b.blocks:
            if isinstance(block,GQA):
                self.assertEqual(block.recall_attention.__func__,GQA.recall_attention_hard)

if __name__=="__main__": unittest.main(verbosity=2)
