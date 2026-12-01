import math,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from corpus import write,sha
from evaluate_panel import paired_difference,panel_open,locked_runs,score

class PanelTests(unittest.TestCase):
    def test_paired_delta(self):
        def v(x):return {"per_document":{"1":[x*math.log(2),0,1],"2":[2*x*math.log(2),0,2]}}
        a={s:v(x) for s,x in [(1,2),(2,3),(3,4)]};b={s:v(1) for s in a}
        r=paired_difference(a,b,replicates=30)
        self.assertAlmostEqual(r["mean_paired_bpb_delta"],2)
        self.assertAlmostEqual(r["document_bootstrap_95_conditional_on_seeds"][0],2)
        b[1]["per_document"]["1"][2]=2
        with self.assertRaises(ValueError):paired_difference(a,b,replicates=30)
    def test_panel_hash_and_mask(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);raw=np.array([[1,2,3,4,5],[6,7,0,0,0]],dtype=np.uint8)
            raw.tofile(p/"panel.bin");np.save(p/"panel_lengths.npy",np.array([4,1],dtype=np.int64));np.save(p/"panel_docs.npy",np.array([1,2],dtype=np.int64))
            m={"context":4,"panel_rows":2,"counts":{"withheld_targets":5,"withheld_docs":2},"panel_files":{n:sha(p/n) for n in ("panel.bin","panel_lengths.npy","panel_docs.npy")}}
            write(p/"panel.json",m);x,l,d=panel_open(p,p/"panel.json",4)
            class Zero(torch.nn.Module):
                def forward(self,x):return torch.zeros(*x.shape,256)
            r=score(Zero(),x,l,d,"cpu")
            self.assertEqual(r["targets"],5);self.assertAlmostEqual(r["bpb"],8,places=5)
            with (p/"panel.bin").open("r+b") as f:f.write(b"\xff")
            with self.assertRaises(ValueError):panel_open(p,p/"panel.json",4)
    def test_candidate_denied(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);write(p/"recipe.json",{"status":"CANDIDATE_ONLY_NOT_ADMITTED"})
            write(p/"manifest.json",{"data_admission":"CANDIDATE_ONLY","fixture":False});write(p/"campaign.json",{})
            with self.assertRaisesRegex(ValueError,"candidate pack forbidden"):locked_runs(p/"recipe.json",p,p/"campaign.json",p)
if __name__=="__main__":unittest.main(verbosity=2)
