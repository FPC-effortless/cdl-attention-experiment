import json,os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch.nn import functional as F
import sweep as s
from lagbank import LagBank
CONFIGS=[(32,.0015),(64,.0025)]
def build(seed,i):return LagBank(s.setup(seed,False),CONFIGS[i][0],seed)
def train(job,prefix="lag",roster=None):
    stage,seed,i,steps=job;m=build(seed,i);opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=CONFIGS[i][1])
    rng=np.random.default_rng(31615+seed);language=np.random.default_rng(7015)
    train,_=s.old.split(seed)
    for step in range(steps):
        m.train();m.native.eval()
        binding=step<48 or step%5==0;cells=[]
        count=int(rng.choice([0,0,1,2,2]));names=s.NAMES if rng.random()<.3 else tuple(rng.choice(s.TRAIN_NAMES,4,replace=False))
        if roster is not None and names is not s.NAMES:names=roster(step)
        aug=rng.random()<.55;words=s.TRAIN_WORDS[rng.integers(len(s.TRAIN_WORDS))]
        for j in range(3):
            w=train[rng.integers(len(train))];f=2*int(rng.integers(2))+w[5]%2
            pair=words if aug else s.FAMILIES[f]
            rows=s.render(w,f,names,pair,count,rng)
            if binding:
                short=[]
                for text,y in rows[2:]:
                    hist,q=text.split("What code");p,rest=hist.split(pair[1]+":",1)
                    short.append((p+rest.split(". ",1)[1]+"What code"+q,y))
                rows=short
            cells.extend(rows)
        x,y=s.old.tensor(cells);z,g,_,_=m.memory(x)
        loss=F.cross_entropy(z[:,-1],y)
        if step>=48:
            with torch.no_grad():base=m.native(x)[:,-1]
            loss+=F.cross_entropy(base*(1-g[:,-1])+z[:,-1]*g[:,-1],y)
        if step%8==0:
            a=torch.from_numpy(s.CORP.batch("train",language,2,64))
            lm=m(a[:,:-1]);loss+=.6*F.cross_entropy(lm.flatten(0,1),a[:,1:].flatten())
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
    r=dict(recipe=i,seed=seed,steps=steps,scores=s.assess(m,seed,False,False))
    (s.ROOT/"results"/f"{prefix}-{stage}-{i}-{seed}.json").write_text(json.dumps(r))
    if stage=="long":torch.save(m.state_dict(),s.ROOT/"weights"/f"{prefix}-{i}-{seed}.pt")
    return r
def audit(job):
    seed,i=job;m=build(seed,i);m.load_state_dict(torch.load(s.ROOT/"weights"/f"lag-{i}-{seed}.pt",weights_only=True));m.eval()
    with torch.inference_mode():
        x=torch.arange(13,94)[None,:];z=m(x);_,st=m(x[:,:46],carry=True);chunk=m(x[:,46:],state=st)
        err=(z[:,46:]-chunk).abs().max().item();assert err<.003
    out=dict(enabled=s.assess(m,seed,True,True),max_chunk_error=err);m.disabled=True
    out["disabled"]=s.assess(m,seed,True,True);return out
if __name__=="__main__":
    torch.set_num_threads(1);s.CORP=s.old.load_corpus(os.environ.get("COG_CORPUS","trace_corpus"))
    with ProcessPoolExecutor(3) as ex:a=list(ex.map(train,[("short",seed,i,192) for i in range(2) for seed in s.SEEDS]))
    best=max(range(2),key=lambda i:s.rank(a,i))
    with ProcessPoolExecutor(3) as ex:list(ex.map(train,[("long",seed,best,1024) for seed in s.SEEDS]))
    with ProcessPoolExecutor(3) as ex:r=list(ex.map(audit,[(seed,best) for seed in s.SEEDS]))
    (s.ROOT/"lag_audit.json").write_text(json.dumps(dict(configs=CONFIGS,best=best,results=dict(zip(s.SEEDS,r))),separators=(",",":")))
