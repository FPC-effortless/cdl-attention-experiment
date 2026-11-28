"""Matched practice schedules, immediate retention and complete binary lookup cubes."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

for folder in ("cog-reversal-loss-006","cog-fact-pairing-005","cog-context-binding-004","cog-fact-diagnosis-003","cog-adaptive-repair-002","cog-balance-001","unified-search-002"):
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent/folder))
from run import reversal, blocks, batches, build_model, grids, ids, load_corpus


def pool(seed):
    return [batches(next(blocks(seed,d,True)),True) for d in ("symbol","english")]

@torch.inference_mode()
def score(model,batch):
    z=model(ids([s for s,_ in batch]))[:,-1]
    y=torch.tensor([v for _,v in batch])
    return (z.argmax(-1)==y).reshape(-1,4).all(1).int().tolist()

@torch.inference_mode()
def cubes(model):
    import itertools
    rng=np.random.default_rng(169731)
    result=[]
    for _ in range(48):
        digits=rng.choice(4,size=2,replace=False)
        suffix=rng.integers(4,size=3)
        order=rng.permutation(4)
        prompts=[];truth=[]
        for a,b,q in itertools.product(range(2),repeat=3):
            vals=[digits[a],digits[b],*suffix[:2]]
            history="".join(f"!{'abcd'[k]}{vals[k]}" for k in order)+f"~d{suffix[2]}"
            prompts.append(history+f"#{'ab'[q]}00=");truth.append(int(digits[b if q else a]))
        pred=(model(ids(prompts))[:,-1].argmax(-1)-48).tolist()
        result.append(dict(pred=pred,truth=truth,prompts=prompts))
    return result

def fit(arm,seed,schedule,corpus_dir,out):
    torch.set_num_threads(1)
    model=build_model(arm,seed)
    opt=torch.optim.AdamW(model.parameters(),lr=.0008,betas=(.9,.95),weight_decay=.01)
    data=pool(seed);corp=load_corpus(Path(corpus_dir));rng=np.random.default_rng(seed+311903)
    # Domain alternates every update. One domain gets 128 updates for four batches.
    group={"consecutive":32,"spaced":4,"full_pass":1}[schedule]
    replay=hashlib.sha256();poolhash=hashlib.sha256()
    for domain in data:
        for batch in domain:
            for text,v in batch:poolhash.update(text.encode()+bytes([v]))
    events=[];previous={}
    for step in range(256):
        d=step%2;i=(step//2//group)%4;batch=data[d][i];key=(d,i)
        model.eval();before=score(model,batch)
        model.train();opt.zero_grad()
        x=ids([s for s,_ in batch]);y=torch.tensor([v for _,v in batch])
        z=model(x)[:,-1];(F.cross_entropy(z,y)+reversal(z,y)).backward()
        if step%4==0:
            xy=torch.from_numpy(corp.batch("train",rng,4,128));replay.update(xy.numpy().tobytes())
            F.cross_entropy(model(xy[:,:-1]).flatten(0,1),xy[:,1:].flatten()).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
        model.eval();after=score(model,batch)
        events.append(dict(step=step,d=d,i=i,before=before,after=after))
        previous[key]=after
    model.eval()
    result=dict(arm=arm,seed=seed,schedule=schedule,events=events,exposure=poolhash.hexdigest(),replay=replay.hexdigest(),
                terminal=[[score(model,b) for b in dom] for dom in data],held={d:grids(model,d) for d in ("symbol","english")},cubes=cubes(model))
    Path(out).write_text(json.dumps(result,separators=(",",":")))

if __name__=="__main__":
    fit(sys.argv[1],int(sys.argv[2]),*sys.argv[3:])
