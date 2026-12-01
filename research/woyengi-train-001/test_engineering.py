"""Engineering tests only; never interpret fixtures as scientific model fits."""
import hashlib,json,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from corpus import compile_pack,verify_pack,read,write,sha,quotas,schedules
from models import ARMS,preflight,LiquidStyleLM
from train import rate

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
        for arm in ARMS:
            with self.subTest(arm=arm): print(json.dumps(preflight(arm)),flush=True)
    def test_sliding_boundary(self):
        torch.set_num_threads(1);torch.manual_seed(19);m=LiquidStyleLM().eval();x=torch.arange(281)[None]%256
        with torch.no_grad():
            y=m(x);a,s=m(x[:,:263],carry=True);b,s=m(x[:,263:],s,True)
        self.assertLess(float((y-torch.cat((a,b),1)).abs().max()),1e-4)
        self.assertEqual(s[1][0].size(2),255);self.assertEqual(s[3][0].size(2),281)
if __name__=="__main__":unittest.main(verbosity=2)
