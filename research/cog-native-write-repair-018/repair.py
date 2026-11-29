"""Native COG training interventions. No change to the model's forward method."""
import itertools
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "cog-load-transfer-015"))
import sweep as s

# Factorial screen: lexical coverage, balanced question targets, address supervision.
CONFIG = list(itertools.product([False, True], repeat=3))
SOURCE = (("Fact","Fibs"),("File","Fibs"),("Test","Tale"),("Seal","Scam"),
          ("Sure","Scam"),("Firm","Fibs"),("Good","Harm"),("Oath","Scam"))
FACT = re.compile(r"([A-Za-z]{3}):([0-3])")
def bystander_rows(rows):
    out = []
    for i,(text,_) in enumerate(rows):
        facts = list(FACT.finditer(text))
        item = facts[-2+i%2]
        out.append((text.rsplit(" ",1)[0]+" "+item[1]+"?",ord(item[2])))
    return out

def alignment(m,rows):
    texts = [r[0] for r in rows]
    x = s.old.ids(texts)
    p = m.parent
    h,_,_ = p.local(x,p.core.emb)
    l = p.core.blocks[0]
    u = l.norm(h)
    keys = F.normalize(l.address(u)[...,8:],dim=-1)
    q = F.normalize(l.readaddr(u[:,-1])[:,8:],dim=-1)
    records = [list(FACT.finditer(t)) for t in texts]
    indices = torch.tensor([[a.start(2) for a in rs] for rs in records])
    names = [[a[1] for a in rs] for rs in records]
    k = keys[torch.arange(len(rows))[:,None],indices]
    similarity = k @ k.transpose(1,2)
    equal = torch.tensor([[[a==b for b in ns] for a in ns] for ns in names])
    target = torch.tensor([[name==t.split()[-1][:-1] for name in ns] for t,ns in zip(texts,names)])
    logits = 5*(k*q[:,None,:]).sum(-1)
    return ((similarity-equal.float())**2).mean() + (logits.logsumexp(1)-logits.masked_fill(~target,-torch.inf).logsumexp(1)).mean()

def fit(job):
    seed,i,steps=job
    varied,balanced,align=CONFIG[i]
    rng=np.random.default_rng(seed+1800)
    prose=np.random.default_rng(1818)
    train,_=s.old.split(seed)
    m=s.setup(seed,False)
    opt=torch.optim.AdamW(m.parameters(),lr=.0004,betas=(.9,.95))
    for step in range(steps):
        w=train[rng.integers(len(train))]
        f=2*int(rng.integers(2))+w[5]%2
        ns=tuple(rng.choice(s.TRAIN_NAMES,4,replace=False))
        pair=SOURCE[rng.integers(len(SOURCE))]
        a,b,c=rng.random(3)
        names=ns if varied and a<.65 else s.NAMES
        words=pair if varied and b<.65 else s.FAMILIES[f]
        count=2 if c<.75 else 0
        first=s.render(w,f,names,words,count,rng)
        second=s.render(s.old.swap(w),f,names,words,count,rng)
        if balanced and count and step%2==0:
            second=bystander_rows(second)
        rows=first+second
        z,y=s.old.forward(m,rows)
        loss=F.cross_entropy(z,y)
        if align:
            loss=loss+.35*alignment(m,rows)
        lm=torch.from_numpy(CORP.batch("train",prose,2,64))
        z=m(lm[:,:-1])
        loss=loss+.15*F.cross_entropy(z.flatten(0,1),lm[:,1:].flatten())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True)
        opt.step()
    if steps>48:
        torch.save(m.state_dict(),ROOT/f"{seed}-{i}.pt")
    scores=s.assess(m,seed,False,False)
    out={p:sum(v) for p,v in scores.items()}
    (ROOT/f"dev-{steps}-{i}-{seed}.json").write_text(json.dumps(out))
    return out

@torch.inference_mode()
def audit(job):
    seed,i=job
    m=s.setup(seed,False).eval()
    if i>=0:
        m.load_state_dict(torch.load(ROOT/f"{seed}-{i}.pt",weights_only=True))
    scores=s.assess(m,seed,True,True)
    _,(_,ws)=s.old.split(seed)
    rng=np.random.default_rng(3315)
    flags=[]
    for w in ws:
        for f in range(4):
            if s.old.parity(w,f)==1:
                flags.append(bystander_rows(s.render(w,f,s.NAMES,s.FAMILIES[f],2,rng)))
    scores["bystanders"]=[]
    for j in range(0,len(flags),12):
        z,y=s.old.forward(m,sum(flags[j:j+12],[]))
        scores["bystanders"]+=(z.argmax(-1)==y).reshape(-1,4).all(1).int().tolist()
    rng=np.random.default_rng(527)
    lm=torch.from_numpy(CORP.batch("dev",rng,32,128))
    z=m(lm[:,:-1])
    scores["dev_bpb"]=F.cross_entropy(z.flatten(0,1),lm[:,1:].flatten()).item()/np.log(2)
    (ROOT/f"audit-{i}-{seed}.json").write_text(json.dumps(scores))
def ranked(steps,configs):
    def metric(i):
        ds=[json.loads((ROOT/f"dev-{steps}-{i}-{seed}.json").read_text()) for seed in s.SEEDS]
        return sum(sum(d.values()) for d in ds)
    return sorted(configs,key=metric,reverse=True)
if __name__=="__main__":
    torch.set_num_threads(1)
    CORP=s.old.load_corpus("trace_corpus")
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(fit,[(seed,i,32) for i in range(8) for seed in s.SEEDS]))
        finalists=sorted(set([0,7]+ranked(32,range(8))[:2]))
        list(pool.map(fit,[(seed,i,128) for i in finalists for seed in s.SEEDS]))
        best=ranked(128,finalists)[0]
        (ROOT/"selection.json").write_text(json.dumps(dict(finalists=finalists,best=best)))
        list(pool.map(audit,[(seed,i) for i in sorted(set([-1,0,7,best])) for seed in s.SEEDS]))
