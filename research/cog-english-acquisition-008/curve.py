"""English-only controlled acquisition curves with unchanged native models."""
from pathlib import Path
import hashlib
import itertools
import json
import sys
import numpy as np
import torch
from torch.nn import functional as F

for name in ("cog-reversal-loss-006","cog-context-binding-004","cog-fact-diagnosis-003","cog-balance-001","unified-search-002","cog-fact-pairing-005","cog-adaptive-repair-002"):
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent/name))
from run import reversal
from scale import build_model
from trace_fault import ids

NAMES=("Ada","Ben","Cia","Dan")
NOVEL=("Ema","Fay","Gus","Hal")
LEVELS=("one","neutral","two","gap","delay","record","rumor")

def render(world,level,names):
    a,b,x,y,order,noise=world
    prompts=[]
    for v,w in ((x,y),(y,x)):
        pair=[(a,v),(b,w)]
        if order:pair.reverse()
        for key,digit in ((a,v),(b,w)):
            records=[(key,digit)] if level=="one" else pair
            text=""
            for k,n in records:
                if level=="neutral" and k!=key:
                    text+="---: "+" "*10+"---:-. "
                    continue
                pad=" "*10
                text+=("Log: "+(pad if level!="gap" else "")+names[k]+":"+(pad if level=="gap" else "")+str(n)+". ")
            if level in ("delay","record","rumor"):
                other=next(k for k in range(4) if k not in (a,b))
                extra={"delay":"---: ---:-. ","record":f"Log: {names[other]}:{noise}. ","rumor":f"Fib: {names[a]}:{noise}. "}[level]
                text+=extra
            prompts.append((text+f"What code for {names[key]}?",48+digit))
    return prompts

def pools(seed):
    rng=np.random.default_rng(seed)
    worlds=[(a,b,x,y,o,n) for a,b in itertools.combinations(range(4),2) for x,y in itertools.combinations(range(4),2) for o in (0,1) for n in range(4)]
    rng.shuffle(worlds)
    # Eight distinct base grids. Four disjoint label pairs per two-grid update.
    train=[]
    for _ in range(4):
        used={p[:5] for p in train}
        first=next(w for w in worlds if w[:5] not in used)
        other=next(w for w in worlds if set(w[2:4]).isdisjoint(first[2:4]) and w[:5] not in used)
        train.extend((first,other))
    used={w[:5] for w in train};held=[]
    for w in worlds:
        if w[:5] not in used:
            used.add(w[:5]);held.append(w)
    return train,held

@torch.no_grad()
def evaluate(m,rows):
    flags=[];singles=[]
    for i in range(0,len(rows),8):
        cells=sum(rows[i:i+8],[]);x=ids([s for s,v in cells]);y=torch.tensor([v for s,v in cells])
        c=(m(x)[:,-1].argmax(-1)==y).reshape(-1,4)
        flags.extend(c.all(1).int().tolist());singles.extend(c.float().mean(1).tolist())
    return dict(correct=sum(flags),total=len(flags),single=np.mean(singles),flags=flags)

def run(arm,seed,level,out):
    torch.set_num_threads(1)
    m=build_model(arm,seed);opt=torch.optim.AdamW(m.parameters(),lr=.0008,betas=(.9,.95),weight_decay=.01)
    train,held=pools(seed)
    rows=[render(w,level,NAMES) for w in train]
    digest=hashlib.sha256(repr(rows).encode()).hexdigest();events=[]
    for step in range(256):
        batch=rows[2*(step%4):2*(step%4)+2];cells=sum(batch,[])
        m.train();opt.zero_grad()
        z=m(ids([s for s,v in cells]))[:,-1];y=torch.tensor([v for s,v in cells])
        (F.cross_entropy(z,y)+reversal(z,y)).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
        m.eval();events.append(evaluate(m,batch)["flags"])
    seen_prompts={s for row in rows for s,v in row}
    outdata=dict(arm=arm,seed=seed,level=level,training_sha=digest,events=events,train=evaluate(m,rows))
    for label,names in (("held",NAMES),("new_names",NOVEL)):
        test=[render(w,level,names) for w in held]
        outdata[label]=evaluate(m,test)
        outdata[label]["reused_prompts"]=sum(s in seen_prompts for row in test for s,v in row)
    Path(out).write_text(json.dumps(outdata,allow_nan=False))
if __name__=="__main__":
    run(sys.argv[1],int(sys.argv[2]),sys.argv[3],sys.argv[4])
