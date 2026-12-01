"""Engineering tests only; never interpret fixtures as scientific model fits."""
import hashlib,json,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from corpus import compile_pack,verify_pack,read,write,sha,quotas,schedules
from models import ARMS,preflight,LiquidStyleLM,build,logits
from train import rate,checkpoint,restore,campaign_lock,code_lock

class TestEngineering(unittest.TestCase):
    def test_quota_exact(self):
        self.assertEqual(quotas(13,{"a":50,"b":30,"c":20}),{"a":6,"b":4,"c":3})
    def test_orders(self):
        pools={"a":list(range(80)),"b":list(range(80,160))}
        s=[{"name":"first","windows":40,"mixture_pct":{"a":75,"b":25}},{"name":"second","windows":40,"mixture_pct":{"a":25,"b":75}}]
        x,y,r=schedules(pools,s,9001)
        self.assertEqual(len(set(x)),80);self.assertEqual(sorted(x),sorted(y));self.assertFalse(np.array_equal(x,y))
        self.assertTrue(np.array_equal(x,schedules(pools,s,9001)[0]))
        self.assertEqual(r[0]["category_windows"],{"a":30,"b":10})
        with self.assertRaises(ValueError):schedules({"a":[1],"b":[2]},s,9001)
    def fixture(self,p):
        recipe={"recipe":{"calibration":{"context":8,"global_sequences_per_update":2,"updates":4,"target_bytes":64}},
        "corpus":{"sources":{"web":["fixture/web"],"code":["fixture/code"]},"stage_mixture":[{"name":"first","updates":3,"mixture_pct":{"web":67,"code":33}},{"name":"second","updates":1,"mixture_pct":{"web":0,"code":100}}]},
        "runs":[{"seed":9001}]}
        write(p/"recipe.json",recipe)
        docs=[]
        for i in range(12):
            cat="web" if i%2==0 else "code";s="dev" if i>=10 else "train"
            text=f"document-{i:02d}-"+("a" if cat=="web" else "b")*35
            docs.append(dict(doc_id=str(i),near_group=str(i),split_group=str(i),category=cat,split=s,dataset="fixture/"+cat,revision="a"*40,license="fixture",text=text,sha256=hashlib.sha256(text.encode()).hexdigest()))
        def inventory():
            (p/"docs.jsonl").write_text("".join(json.dumps(d)+"\n" for d in docs))
            write(p/"review.json",{"fixture":True,"status":"FIXTURE_ONLY","inventory_sha256":sha(p/"docs.jsonl"),"recipe_sha256":sha(p/"recipe.json"),"rights_evidence":"fixture","dedup_evidence":"fixture","contamination_evidence":"fixture","reviewer":"fixture","sources":[{"dataset":"fixture/"+c,"revision":"a"*40,"license":"fixture"} for c in ("web","code")]})
        inventory();return docs,inventory
    def test_pack_and_tamper(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);self.fixture(p)
            m=compile_pack(p/"recipe.json",p/"docs.jsonl",p/"review.json",p/"pack")
            self.assertEqual(m["target_bytes"],64);self.assertTrue(m["fixture"]);verify_pack(p/"pack",p/"recipe.json")
            self.assertEqual(m["dev_targets"],2*(len("document-00-"+"a"*35)-1))
            f=p/"pack"/"train.bin"
            with f.open("r+b") as h:h.write(b"\xff")
            with self.assertRaises(ValueError):verify_pack(p/"pack",p/"recipe.json")
    def test_leakage_and_protected_split(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);d,refresh=self.fixture(p)
            d[-1]["split_group"]=d[0]["split_group"];refresh()
            with self.assertRaises(ValueError):compile_pack(p/"recipe.json",p/"docs.jsonl",p/"review.json",p/"pack")
            d[-1]["split_group"]=d[-1]["doc_id"];d[-1]["split"]="test";refresh()
            with self.assertRaises(ValueError):compile_pack(p/"recipe.json",p/"docs.jsonl",p/"review.json",p/"pack")
            self.assertFalse((p/"pack").exists())
    def test_lr(self):
        self.assertAlmostEqual(rate(0,12800,.0006),.0006/256);self.assertAlmostEqual(rate(255,12800,.0006),.0006)
        self.assertAlmostEqual(rate(11519,12800,.0006),.0006);self.assertAlmostEqual(rate(12799,12800,.0006),.00006)
    def test_all_eight(self):
        torch.set_num_threads(1)
        for seed in (9001,9011,9029):
            for arm in ARMS:
                with self.subTest(arm=arm,seed=seed): print(json.dumps(preflight(arm,seed)),flush=True)
    def test_stage_receipt_recount(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);self.fixture(p);q=p/"pack"
            compile_pack(p/"recipe.json",p/"docs.jsonl",p/"review.json",q)
            a=np.load(q/"staged_ce-9001.npy",allow_pickle=False);cat=np.load(q/"train_categories.npy",allow_pickle=False)
            i=next(i for i in range(6) if cat[a[i]]!=cat[a[6]])
            a[i],a[6]=a[6],a[i]
            np.save(q/"staged_ce-9001.npy",a,allow_pickle=False)
            m=read(q/"manifest.json");m["files"]["staged_ce-9001.npy"]=sha(q/"staged_ce-9001.npy");write(q/"manifest.json",m)
            with self.assertRaisesRegex(ValueError,"stage category quota mismatch"):verify_pack(q,p/"recipe.json")
    def test_resume_exact(self):
        torch.set_num_threads(1);torch.manual_seed(17)
        with tempfile.TemporaryDirectory() as td:
            out=Path(td);m=torch.nn.Sequential(torch.nn.Linear(3,4),torch.nn.Dropout(.2),torch.nn.Linear(4,1))
            opt=torch.optim.AdamW(m.parameters(),lr=.001);lock={"device":"cpu","run_id":"engineering-fixture"}
            def step(model,optimizer):
                optimizer.zero_grad();x=torch.randn(5,3);target=torch.randn(5,1)
                loss=(model(x)-target).square().mean();loss.backward();optimizer.step();return float(loss.detach())
            l1=step(m,opt);p=checkpoint(out,1,m,opt,lock,[{"loss":l1}],0.)
            l2=step(m,opt);wanted={k:v.clone() for k,v in m.state_dict().items()};rng=torch.get_rng_state().clone()
            other=torch.nn.Sequential(torch.nn.Linear(3,4),torch.nn.Dropout(.2),torch.nn.Linear(4,1));o2=torch.optim.AdamW(other.parameters(),lr=.001)
            restore(p,other,o2,lock,1)
            self.assertEqual(l2,step(other,o2));self.assertTrue(all(torch.equal(wanted[k],v) for k,v in other.state_dict().items()));self.assertTrue(torch.equal(rng,torch.get_rng_state()))
            with self.assertRaises(ValueError):restore(p,other,o2,dict(lock,run_id="wrong"),2)
    def test_campaign_binding(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);write(p/"r.json",{});write(p/"m.json",{})
            c={"status":"APPROVED","campaign_id":"fixture","reviewer":"fixture","compute_authority":"fixture","resource_receipt":"fixture","recipe_sha256":sha(p/"r.json"),"pack_sha256":sha(p/"m.json"),"code":code_lock(),"device":"cpu","microbatch":2,"threads":1,"max_updates":4,"peak_lr":.0006}
            write(p/"c.json",c);write(p/"a.json",{"status":"APPROVED","run_id":"fixture","campaign_sha256":sha(p/"c.json"),"reviewer":"fixture","resource_receipt":"fixture"})
            args=[p/"c.json",p/"a.json","fixture",p/"r.json",p/"m.json","cpu",2,1,4]
            self.assertEqual(campaign_lock(*args)["peak_lr"],.0006)
            c["peak_lr"]=.0009;write(p/"c.json",c)
            with self.assertRaises(ValueError):campaign_lock(*args)
    def test_noncontiguous_batched_nanogpt(self):
        torch.set_num_threads(1)
        x=torch.arange(2*33).reshape(2,33)%256
        z=x[:,:-1];self.assertFalse(z.is_contiguous())
        m=build("nanoGPT",9001)
        a=logits(m,z);b=logits(m,z.contiguous())
        self.assertTrue(torch.equal(a,b))
        torch.nn.functional.cross_entropy(a.flatten(0,1),x[:,1:].flatten()).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))
    def test_sliding_boundary(self):
        torch.set_num_threads(1);torch.manual_seed(19);m=LiquidStyleLM().eval();x=torch.arange(281)[None]%256
        with torch.no_grad():
            y=m(x);a,s=m(x[:,:263],carry=True);b,s=m(x[:,263:],s,True)
        self.assertLess(float((y-torch.cat((a,b),1)).abs().max()),1e-4)
        self.assertEqual(s[1][0].size(2),255);self.assertEqual(s[3][0].size(2),281)
if __name__=="__main__":unittest.main(verbosity=2)
