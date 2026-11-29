"""Teach the same generic recurrent bank to bind names before and during revisions."""
import json,os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from content import ContentCOG
import sweep as s
CONFIGS=[(0,.0008),(96,.0008),(96,.002)]
def build(seed):
    m=ContentCOG(s.setup(seed,False),64,seed,True)
    m.native_gain=nn.Parameter(torch.tensor(.25));return m
def train(job):
    stage,seed,i,steps=job;m=build(seed);m.capture=True
    warm,lr=CONFIGS[i]
    rng=np.random.default_rng(6115+seed);language=np.random.default_rng(77715)
    pool,_=s.old.split(seed);opt=torch.optim.AdamW(m.parameters(),lr=lr,betas=(.9,.95))
    for step in range(steps):
        m.train();w=pool[rng.integers(len(pool))];f=2*int(rng.integers(2))+w[5]%2
        names=s.NAMES if rng.random()<.35 else tuple(rng.choice(s.TRAIN_NAMES,4,replace=False))
        words=s.FAMILIES[f] if rng.random()<.5 else s.TRAIN_WORDS[rng.integers(len(s.TRAIN_WORDS))]
        count=int(rng.choice([0,0,1,2,2]));binding=step<warm or step%5==0
        cells=[]
        for world in (w,s.old.swap(w)):
            rows=s.render(world,f,names,words,count,rng)
            if binding:
                short=[]
                for text,y in rows[2:]:
                    history,q=text.split("What code");prefix,rest=history.split(words[1]+":",1)
                    distract=rest.split(". ",1)[1]
                    short.append((prefix+distract+"What code"+q,y))
                rows=short
            cells.extend(rows)
        x,y=s.old.tensor(cells);z=m(x)[:,-1]
        loss=F.cross_entropy(z,y)+.65*F.cross_entropy(m.branch_logits[:,-1],y)
        if step%2==0:
            a=torch.from_numpy(s.CORP.batch("train",language,2,64));lm=m(a[:,:-1])
            loss+=.30*F.cross_entropy(lm.flatten(0,1),a[:,1:].flatten())
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
    m.capture=False
    r=dict(recipe=i,seed=seed,steps=steps,scores=s.assess(m,seed,False,False))
    (s.ROOT/"results"/f"boot-{stage}-{i}-{seed}.json").write_text(json.dumps(r))
    if stage=="long":torch.save(m.state_dict(),s.ROOT/"weights"/f"boot-{i}-{seed}.pt")
    return r
def audit(job):
    seed,i=job;m=build(seed);m.load_state_dict(torch.load(s.ROOT/"weights"/f"boot-{i}-{seed}.pt",weights_only=True));m.eval()
    with torch.inference_mode():
        x=torch.arange(13,94)[None,:];z=m(x);_,st=m(x[:,:46],carry=True);chunk=m(x[:,46:],state=st)
        err=(z[:,46:]-chunk).abs().max().item();assert err<.003
    out=dict(enabled=s.assess(m,seed,True,True),max_chunk_error=err,native_gain=float(m.native_gain.detach()))
    m.disabled=True;out["disabled"]=s.assess(m,seed,True,True)
    return out
if __name__=="__main__":
    torch.set_num_threads(1);s.CORP=s.old.load_corpus(os.environ.get("COG_CORPUS","trace_corpus"))
    with ProcessPoolExecutor(3) as ex:a=list(ex.map(train,[("short",seed,i,192) for i in range(3) for seed in s.SEEDS]))
    best=max(range(3),key=lambda i:s.rank(a,i))
    with ProcessPoolExecutor(3) as ex:list(ex.map(train,[("long",seed,best,896) for seed in s.SEEDS]))
    with ProcessPoolExecutor(3) as ex:r=list(ex.map(audit,[(seed,best) for seed in s.SEEDS]))
    (s.ROOT/"boot_audit.json").write_text(json.dumps(dict(configs=CONFIGS,best=best,results=dict(zip(s.SEEDS,r))),separators=(",",":")))
