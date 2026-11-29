"""Identify the actual behavior behind a strict source-pair failure."""
import os,json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from collections import Counter
import sweep as s
import confirm as c
@torch.inference_mode()
def trace(job):
    fam,seed=job;m,_=c.load(fam,seed);m.eval()
    _,(_,held)=s.old.split(seed);cases=[(w,f) for w in held for f in range(4) if s.old.parity(w,f)==1]
    out={}
    for label,pair in (("known",None),("novel",s.TEST_WORDS)):
        counts=Counter();rng=np.random.default_rng(3315)
        for i in range(0,len(cases),12):
            group=cases[i:i+12]
            samples=sum([s.render(w,f,s.NAMES,pair or s.FAMILIES[f],0,rng) for w,f in group],[])
            z,y=s.old.forward(m,samples);z=z.reshape(-1,4,z.shape[-1]);y=y.reshape(-1,4)
            p=z.argmax(-1);j=torch.arange(len(group));new,old=y[:,0],y[:,2]
            a=z[j,0,new]-z[j,0,old];b=z[j,2,new]-z[j,2,old]
            measures=dict(accept_both=(p[:,0]==new)&(p[:,2]==new),reject_both=(p[:,0]==old)&(p[:,2]==old),
                          switch_correct=(p[:,0]==new)&(p[:,2]==old),switch_reverse=(p[:,0]==old)&(p[:,2]==new),
                          correct_bystander=(p[:,1]==y[:,1])&(p[:,3]==y[:,3]),same_target=p[:,0]==p[:,2],
                          margin_moves_correct=a>b,both_margins_correct=(a>0)&(b<0),strict=(p==y).all(1))
            counts.update({k:int(v.sum()) for k,v in measures.items()});counts["n"]+=len(group)
        out[label]=dict(counts)
    return out
if __name__=="__main__":
    torch.set_num_threads(1);best=json.loads((s.ROOT/"decision.json").read_text())["best"]
    jobs=[(f,seed) for f in ("parent",best) for seed in s.SEEDS]
    with ProcessPoolExecutor(3) as ex:r=list(ex.map(trace,jobs))
    (s.ROOT/"source_response.json").write_text(json.dumps({f"{f}:{seed}":v for (f,seed),v in zip(jobs,r)},indent=2))
