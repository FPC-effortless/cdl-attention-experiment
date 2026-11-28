"""Change only the training loss on the existing four-digit balanced grids."""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

for directory in ("cog-fact-pairing-005","cog-context-binding-004","cog-fact-diagnosis-003","cog-adaptive-repair-002","cog-balance-001","unified-search-002"):
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent/directory))
from train import blocks, batches
from experiment import grids
from trace_fault import ids
from scale import build_model
from corpus import load_corpus
from confirm_repair import evaluate_confirmation


def margins(scores,labels):
    """Signed correct-digit preference in each cell of each grid."""
    y=labels.reshape(-1,4)
    assert torch.equal(y[:,0],y[:,3]) and torch.equal(y[:,1],y[:,2]) and (y[:,0]!=y[:,1]).all()
    z=scores.reshape(len(y),4,-1)
    return (z.gather(-1,y.unsqueeze(-1))-z.gather(-1,y[:,[1,0,3,2]].unsqueeze(-1))).squeeze(-1)


def reversal(scores,labels):
    cell=margins(scores,labels).reshape(-1,2,2)
    # Reward a reversal across questions in each history and across histories
    # for each question. Each edge compares logits for the same two digits.
    edges=torch.cat([cell.mean(1),cell.mean(2)],dim=1)
    return F.softplus(-edges).mean()


@torch.inference_mode()
def evaluate_seen(model,worlds):
    hits=0; correct=0; interaction=[]
    for start in range(0,len(worlds),4):
        batch=sum(worlds[start:start+4],[])
        x=ids([t for t,_ in batch]);y=torch.tensor([v for _,v in batch])
        z=model(x)[:,-1];mask=(z.argmax(-1)==y).reshape(-1,4)
        hits+=int(mask.all(1).sum());correct+=int(mask.sum())
        interaction.extend(margins(z,y).mean(1).tolist())
    return dict(worlds=len(worlds),grids=hits,single=correct/(4*len(worlds)),mean_margin=np.mean(interaction))


def run(arm,seed,weight,corpus_dir,out):
    torch.set_num_threads(1)
    model=build_model(arm,seed)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0008,betas=(.9,.95),weight_decay=.01)
    corpus=load_corpus(Path(corpus_dir));rng=np.random.default_rng(seed+311903)
    streams=[blocks(seed,d,True) for d in ("symbol","english")]
    seen=[[],[]];order=hashlib.sha256();replay=hashlib.sha256()
    for section in range(64):
        domain=section%2;block=next(streams[domain]);seen[domain].extend(block)
        for t,batch in enumerate(batches(block,True)):
            x=ids([text for text,_ in batch]);y=torch.tensor([v for _,v in batch])
            order.update(x.numpy().tobytes()+y.numpy().tobytes())
            optimizer.zero_grad()
            z=model(x)[:,-1]
            loss=F.cross_entropy(z,y)
            if weight:
                loss=loss+weight*reversal(z,y)
            loss.backward()
            if t==0:
                xy=torch.from_numpy(corpus.batch("train",rng,4,128))
                replay.update(xy.numpy().tobytes())
                F.cross_entropy(model(xy[:,:-1]).flatten(0,1),xy[:,1:].flatten()).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
    model.eval()
    with torch.inference_mode():
        rng=np.random.default_rng(781299);loss=[]
        for _ in range(16):
            xy=torch.from_numpy(corpus.batch("dev",rng,8,128))
            loss.append(float(F.cross_entropy(model(xy[:,:-1]).flatten(0,1),xy[:,1:].flatten())/math.log(2)))
        report=dict(arm=arm,seed=seed,weight=weight,steps=256,ordered_sha=order.hexdigest(),replay_sha=replay.hexdigest(),
                    bpb=np.mean(loss),train={d:evaluate_seen(model,seen[i]) for i,d in enumerate(("symbol","english"))},
                    held={d:grids(model,d) for d in ("symbol","english")},transfer=evaluate_confirmation(model,worlds=64,batch_size=8))
    Path(out).write_text(json.dumps(report,indent=2,allow_nan=False))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("arm",choices=["C","GQA","GRU"]);parser.add_argument("seed",type=int)
    parser.add_argument("weight",type=float);parser.add_argument("corpus");parser.add_argument("out")
    args=parser.parse_args();run(args.arm,args.seed,args.weight,args.corpus,args.out)
