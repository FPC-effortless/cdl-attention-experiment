"""Frozen held-out real-document continuation; no synthetic retrieval or QA claims."""
import argparse, hashlib, json, math, random
from pathlib import Path
import torch
from torch.nn import functional as F
from model import Model, Config, GQA
from train import load

@torch.no_grad()
def loss_on_suffix(model,prefix,suffix,remove_archive=False):
    _,state=model(prefix[:,:-1],carry=True)
    if remove_archive:
        layers,last=state
        layers=list(layers)
        for i,block in enumerate(model.blocks):
            if isinstance(block,GQA) and block.mode in ("assisted","fifo"):
                st=dict(layers[i]);st["bank"]=();layers[i]=st
        state=(tuple(layers),last)
    # Replay the last prefix byte after the intervention: all target predictions
    # are downstream of archive removal, including the first suffix byte.
    predictions,_=model(torch.cat((prefix[:,-1:],suffix[:,:-1]),1),state,True)
    return float(F.cross_entropy(predictions.flatten(0,1),suffix.flatten(),reduction="sum"))

def sha(path):
    with open(path,"rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True);p.add_argument("--test",required=True)
    p.add_argument("--train",required=True);p.add_argument("--valid",required=True)
    p.add_argument("--out",required=True);p.add_argument("--device",default="cpu")
    p.add_argument("--documents",type=int,default=16);p.add_argument("--suffix",type=int,default=512)
    p.add_argument("--prefixes",nargs="+",type=int,default=[512,2048,4096,8192])
    a=p.parse_args()
    if min(a.documents,a.suffix,*a.prefixes)<2 or min(a.prefixes)!=512:
        raise ValueError("positive lengths and 512-byte reference required")
    saved=torch.load(a.checkpoint,weights_only=True,map_location="cpu")
    cfg=saved["config"]
    if sha(a.train)!=cfg["train_sha256"] or sha(a.valid)!=cfg["valid_sha256"]:
        raise ValueError("checkpoint corpus identity mismatch")
    here=Path(__file__).resolve().parent
    for rel,expected in cfg["source_sha256"].items():
        if sha(here.parent/rel)!=expected:raise ValueError("checkpoint source identity mismatch: "+rel)
    max_prefix=max(a.prefixes)
    train,valid,test=(load(path,max_prefix+a.suffix-1) for path in (a.train,a.valid,a.test))
    if (train[1]&valid[1]) or (train[1]&test[1]) or (valid[1]&test[1]):
        raise ValueError("exact split overlap")
    eligible=[d for d in test[0] if len(d)>=max_prefix+a.suffix]
    if len(eligible)<a.documents:raise ValueError(f"insufficient held-out documents: {len(eligible)}")
    rng=random.Random(420);selected=rng.sample(eligible,a.documents)
    device=torch.device(a.device)
    model=Model(Config(**cfg["model_config"])).to(device);model.load_state_dict(saved["model"]);model.eval()
    sums={p:0. for p in a.prefixes};removed={p:0. for p in a.prefixes if p>=2048}
    rows=[]
    for doc in selected:
        start=rng.randrange(len(doc)-max_prefix-a.suffix+1)
        z=torch.tensor(list(doc[start:start+max_prefix+a.suffix]),dtype=torch.long,device=device)[None]
        suffix=z[:,max_prefix:]
        row={"document_sha256":hashlib.sha256(doc).hexdigest(),"offset":start,"bpb":{}}
        for length in a.prefixes:
            prefix=z[:,max_prefix-length:max_prefix]
            loss=loss_on_suffix(model,prefix,suffix);sums[length]+=loss
            row["bpb"][str(length)]=loss/a.suffix/math.log(2)
            if length in removed and cfg["model_config"]["mode"] in ("hybrid_assisted","hybrid_assisted_hard","hybrid_fifo"):
                ablated=loss_on_suffix(model,prefix,suffix,True);removed[length]+=ablated
                row.setdefault("archive_removed_bpb",{})[str(length)]=ablated/a.suffix/math.log(2)
        rows.append(row)
    n=a.documents*a.suffix
    result={"mode":cfg["model_config"]["mode"],"seed":cfg["seed"],"checkpoint_step":saved["step"],"training_bytes":saved["seen"],"test_sha256":sha(a.test),"documents":a.documents,"suffix_bytes":a.suffix,"bytes_per_prefix":n,"prefix_bpb":{k:v/n/math.log(2) for k,v in sums.items()},"archive_removed_bpb":{k:v/n/math.log(2) for k,v in removed.items()} if cfg["model_config"]["mode"] in ("hybrid_assisted","hybrid_assisted_hard","hybrid_fifo") else None,"rows":rows,"scope":"held-out next-byte continuation, not question answering or exact historical retrieval"}
    Path(a.out).write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!="rows"}),flush=True)
if __name__=="__main__":main()
