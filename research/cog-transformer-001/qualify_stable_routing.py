"""Paired real-data repair test with identical hard-trained weights, then candidate-trained weights."""
import argparse, json, random, platform, hashlib
from pathlib import Path
import torch
from model import GQA
from diagnose_streaming import train_step, panel
from portability_replay import result, CUTS
from train import load,batch

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--train",required=True);p.add_argument("--valid",required=True);p.add_argument("--out",required=True);p.add_argument("--threads",type=int,default=2)
    a=p.parse_args();torch.set_num_threads(a.threads)
    corpus=load(a.train,4096);valid=load(a.valid,4096)
    if corpus[1]&valid[1]:raise ValueError("split overlap")
    x,_=batch(valid,random.Random(83),4096,1,torch.device("cpu"))
    candidate=GQA.recall_attention;hard=GQA.recall_attention_hard
    cpu=next((s.split(":",1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines() if s.startswith("model name")),None)
    receipt={"cpu":cpu,"threads":a.threads,"torch":str(torch.__version__),"window_sha256":hashlib.sha256(bytes(x[0].tolist())).hexdigest(),"fade_width":.01,"scope":"one-update real-data streaming engineering qualification, not quality","rows":[]}
    try:
        GQA.recall_attention=hard
        frozen=train_step("hybrid_assisted",corpus,4096)
        GQA.recall_attention=candidate
        fresh=train_step("hybrid_assisted",corpus,4096)
        for name,m,method in (("hard_frozen",frozen,hard),("fade_frozen",frozen,candidate),("fade_trained",fresh,candidate)):
            GQA.recall_attention=method
            y,base=panel(m,x,None)
            for cut in CUTS:
                yy,ss=panel(m,x,cut)
                row={"arm":name,**result(y,yy,base,ss,cut)}
                receipt["rows"].append(row)
                print(json.dumps(row,allow_nan=False),flush=True)
                Path(a.out).write_text(json.dumps(receipt,indent=2,allow_nan=False))
    finally:
        GQA.recall_attention=candidate
    if not all(r["strict_same_tolerance_pass"] and r["argmax_mismatches"]==0 for r in receipt["rows"] if r["arm"]!="hard_frozen"):
        raise SystemExit("candidate did not pass original streaming contract")

if __name__=="__main__":main()
