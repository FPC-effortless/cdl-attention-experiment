"""Adaptive training search over frozen splits. Native inference throughout."""
import hashlib, itertools, json, math, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"cog-source-recombination-012"))
from recombine import ids,build_model,format_episode,design,parity
from corpus import load_corpus
PARENT=Path(os.environ.get("COG_PARENT",HERE.parent/"cog-source-recombination-012"))
OUT=HERE/"out"; WEIGHTS=HERE/"weights"
SEEDS=(9731,9743,9769)
BASE=(.0003,0.,0.,0.,False)
# Learning rate, original-binding CE, paired digit ranking, prose CE, paired enrollment.
FIRST=[BASE,(.0008,0,0,0,False)]+[(lr,b,c,.15,True) for lr in (.0003,.0008) for b,c in ((0,0),(.5,0),(0,.5),(.5,.5),(1.,1.))]
def swap(w):return (*w[:2],w[3],w[2],*w[4:])
def key(w):return (w[:2],tuple(sorted(w[2:4])),w[4])
def split(seed):
    train,held=design(seed);keys=sorted(set(map(key,held)))
    rng=np.random.default_rng(seed+14001);rng.shuffle(keys)
    d=set(keys[:len(keys)//2]);t=set(keys[len(keys)//2:])
    assert not d&t and not (d|t)&set(map(key,train))
    return train,[[w for w in held if key(w) in panel] for panel in (d,t)]
def orig(w):
    ans=format_episode(w,0)
    return [(s.rsplit(". ",2)[0]+". "+s.rsplit(". ",1)[1],y) for s,y in ans[2:]]
def tensor(rows):
    return ids([s for s,y in rows]),torch.tensor([y for s,y in rows])
def forward(m,rows):
    x,y=tensor(rows);return m(x)[:,-1],y
def train_model(m,seed,c,steps,checkpoint=None):
    lr,binding,rank,prose,pair=c
    opt=torch.optim.AdamW(m.parameters(),lr=lr,betas=(.9,.95),weight_decay=.01)
    factual=np.random.default_rng(seed+814);language=np.random.default_rng(21014)
    train,_=split(seed);m.train()
    for step in range(steps):
        w,u=[train[i] for i in factual.integers(len(train),size=2)]
        families=factual.integers(2,size=2)
        worlds=[w,swap(w) if pair else u]
        rows=[format_episode(v,2*int(f)+v[5]%2) for v,f in zip(worlds,families)]
        z,y=forward(m,rows[0]+rows[1]);loss=F.cross_entropy(z,y)
        if rank:
            # Correct value must outrank its counterfactual competitor for each question.
            alt=y.reshape(-1,4)[:,[2,0,0,2]].flatten()
            cand=torch.where(alt==y,y.reshape(-1,4)[:,[1,0,3,2]].flatten(),alt)
            gap=z.gather(1,y[:,None])-z.gather(1,cand[:,None])
            loss=loss+rank*F.softplus(1-gap).mean()
        if binding:
            z,y=forward(m,orig(worlds[0])+orig(worlds[1]));loss=loss+binding*F.cross_entropy(z,y)
        if prose:
            a=torch.from_numpy(CORP.batch("train",language,2,64));z=m(a[:,:-1])
            loss=loss+prose*F.cross_entropy(z.flatten(0,1),a[:,1:].flatten())
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
        if checkpoint is not None: checkpoint(step+1,m)
@torch.inference_mode()
def eval_model(m,seed,which,extra=False):
    m.eval();train,panels=split(seed);worlds=panels[which]
    # Each held base grid contributes every value assignment, update and target.
    rows=[(w,f) for w in worlds for f in range(4) if parity(w,f)==1]
    def predict(items):
        z,y=forward(m,items);return z.argmax(1)==y
    def strict(panel):
        chunks=[]
        for i in range(0,len(panel),16):
            group=panel[i:i+16]
            chunks.extend(predict(sum(group,[])).reshape(len(group),-1).tolist())
        return np.asarray(chunks)
    rev=[format_episode(w,f) for w,f in rows];ok=strict(rev)
    # Distinct two-record grids, strict on both questions in both value assignments.
    bykey={key(w):w for w in worlds}
    bound=strict([orig(w)+orig(swap(w)) for w in bykey.values()])
    rng=np.random.default_rng(81503+which)
    bp=[]
    for _ in range(4 if not extra else 16):
        a=torch.from_numpy(CORP.batch("dev",rng,4,64));z=m(a[:,:-1]);bp.append(F.cross_entropy(z.flatten(0,1),a[:,1:].flatten()).item()/math.log(2))
    result=dict(strict=int(ok.all(1).sum()),n=len(ok),binding=int(bound.all(1).sum()),grids=len(bound),
                target=int(ok[:,[0,2]].all(1).sum()),bystander=int(ok[:,[1,3]].all(1).sum()),bpb=np.mean(bp))
    if extra:
        phrased=[[(s.replace("What code for","Give code for"),y) for s,y in r] for r in rev]
        result.update(reword=int(strict(phrased).all(1).sum()),strict_flags=ok.all(1).astype(int).tolist(),binding_flags=bound.all(1).astype(int).tolist())
    return result
def task(spec):
    stage,i,arm,seed,c,steps=spec
    tag=f"{stage}-{i}-{arm}-{seed}";path=OUT/(tag+".json")
    m=build_model(arm,seed);p=PARENT/"weights"/f"{arm}-{seed}-even.pt"
    sha=hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha==json.loads((PARENT/"results"/(p.stem+".json")).read_text())["weights_sha"]
    m.load_state_dict(torch.load(p,weights_only=True))
    if steps:train_model(m,seed,c,steps)
    result=eval_model(m,seed,int(stage=="audit"),stage=="audit")
    if stage=="audit" and arm=="C" and i==1:
        dest=WEIGHTS/(tag+".pt");torch.save(m.state_dict(),dest);result["checkpoint"]=hashlib.sha256(dest.read_bytes()).hexdigest()
    path.write_text(json.dumps(dict(stage=stage,index=i,arm=arm,seed=seed,recipe=c,steps=steps,parent=sha,**result)))
    return dict(index=i,seed=seed,**result)
def batch(specs):
    with ProcessPoolExecutor(max_workers=int(os.environ.get("COG_WORKERS","6"))) as ex:return list(ex.map(task,specs))
def score(rows):
    return np.mean([r["strict"]/r["n"]+.4*r["binding"]/r["grids"]-.03*r["bpb"] for r in rows])
def winner(rows):
    return max(sorted({r["index"] for r in rows}),key=lambda i:score([r for r in rows if r["index"]==i]))
if __name__=="__main__":
    torch.set_num_threads(1);CORP=load_corpus(os.environ.get("COG_CORPUS","trace_corpus"))
    OUT.mkdir(exist_ok=True);WEIGHTS.mkdir(exist_ok=True)
    a=batch([("screen",i,"C",s,c,32) for i,c in enumerate(FIRST) for s in (9743,9769)])
    best=FIRST[winner(a)];lr,b,r,l,p=best
    second=[best,(lr*.5,b,r,l,p),(lr,b+.5,r+.5,max(l,.15),True),(lr*1.5,b,r,max(l,.3),True)]
    b_rows=batch([("refine",i,"C",s,c,72) for i,c in enumerate(second) for s in SEEDS])
    chosen=second[winner(b_rows)]
    (HERE/"selection.json").write_text(json.dumps(dict(first=FIRST,screen_winner=winner(a),second=second,refine_winner=winner(b_rows),chosen=chosen)))
    batch([("audit",i,arm,s,c,steps) for arm in ("C","GQA","GRU") for s in SEEDS for i,c,steps in ((0,BASE,96),(1,chosen,96),(2,BASE,0))])
