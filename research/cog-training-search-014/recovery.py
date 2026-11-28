"""Development-selected curriculum for the seed that failed the 72-step search."""
import json,os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch.nn import functional as F
import search as s
from search import HERE,PARENT,WEIGHTS,split,swap,orig,format_episode,build_model,eval_model,forward
from recombine import NAMES
CONFIGS=[(lr,warm) for lr in (.0003,.001) for warm in (0,64)]
def simple(w):
    # Each question immediately follows its one available fact.
    a,b,x,y=w[:4]
    return [(f"Log:           {NAMES[k]}:{v}. What code for {NAMES[k]}?",48+v) for k,v in ((a,x),(b,y))]
def fit_recovery(job):
    seed,i=job;lr,warm=CONFIGS[i];m=build_model("C",seed);m.load_state_dict(torch.load(PARENT/"weights"/f"C-{seed}-even.pt",weights_only=True))
    rng=np.random.default_rng(55014+seed);lang=np.random.default_rng(55015)
    train,_=split(seed);opt=torch.optim.AdamW(m.parameters(),lr=lr,betas=(.9,.95))
    curve={}
    for step in range(256):
        m.train();w=train[rng.integers(len(train))];u=swap(w)
        # Pair two independent worlds with their value-swapped counterparts.
        v=train[rng.integers(len(train))]
        worlds=[w,u,v,swap(v)]
        if step<warm//2:
            z,y=forward(m,sum([simple(t) for t in worlds],[]));loss=F.cross_entropy(z,y)
        else:
            z,y=forward(m,sum([orig(t) for t in worlds],[]))
            binding=F.cross_entropy(z,y)
            # A question change must reverse preference for the two stored values.
            gaps=(z.gather(1,y[:,None])-z.gather(1,y.reshape(-1,2).flip(1).reshape(-1,1))).reshape(-1,2)
            binding+=.5*F.softplus(2-gaps.sum(1)).mean()
            loss=binding
            if step>=warm:
                f0,f1=rng.integers(2,size=2);fs=(f0,f0,f1,f1)
                z,y=forward(m,sum([format_episode(t,int(2*f+t[5]%2)) for t,f in zip(worlds,fs)],[]))
                z=z.reshape(-1,4,z.size(-1));y=y.reshape(-1,4)
                new,old=y[:,0],y[:,2];j=torch.arange(len(worlds))
                g=z[j,0,new]-z[j,0,old]-z[j,2,new]+z[j,2,old]
                loss=.5*binding+F.cross_entropy(z.flatten(0,1),y.flatten())+.5*F.softplus(2-g).mean()
        a=torch.from_numpy(s.CORP.batch("train",lang,2,64));z=m(a[:,:-1])
        loss+=.15*F.cross_entropy(z.flatten(0,1),a[:,1:].flatten())
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
        if step+1 in (128,256):
            curve[step+1]=eval_model(m,seed,0);torch.save(m.state_dict(),WEIGHTS/f"recover-{seed}-{i}-{step+1}.pt")
    (HERE/"out"/f"recovery-{seed}-{i}.json").write_text(json.dumps(curve))
    return curve
def audit(seed,i,h):
    m=build_model("C",seed);m.load_state_dict(torch.load(WEIGHTS/f"recover-{seed}-{i}-{h}.pt",weights_only=True))
    return eval_model(m,seed,1,True)
if __name__=="__main__":
    torch.set_num_threads(1);s.CORP=s.load_corpus(os.environ.get("COG_CORPUS","trace_corpus"))
    with ProcessPoolExecutor(4) as ex:curves=list(ex.map(fit_recovery,[(9731,i) for i in range(4)]))
    def rank(cell):
        i,h=cell;r=curves[i][h];return (r["strict"],r["binding"],-r["bpb"])
    i,h=max(((i,h) for i in range(4) for h in (128,256)),key=rank)
    with ProcessPoolExecutor(2) as ex:list(ex.map(fit_recovery,[(seed,i) for seed in (9743,9769)]))
    (HERE/"recovery.json").write_text(json.dumps(dict(index=i,horizon=h,results={seed:audit(seed,i,h) for seed in s.SEEDS})))
