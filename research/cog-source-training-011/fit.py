"""Train native readers to distinguish an authoritative revision from a matched rumor."""
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

for folder in ("cog-english-acquisition-008","cog-fact-diagnosis-003"):
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent/folder))
from curve import NAMES, NOVEL, build_model, ids, pools


def scenarios(worlds):
    output=[]
    for a,b,x,y,order,_ in worlds:
        for old,other in ((x,y),(y,x)):
            for target in (a,b):
                for new in sorted(set(range(4))-{x,y}):
                    output.append((a,b,old,other,order,target,new))
    return output


def render(w,panel):
    a,b,x,y,order,target,new=w
    names=NOVEL if panel=="names" else NAMES
    entries=[(a,x),(b,y)]
    if order:entries.reverse()
    prefix="".join(f"Log:           {names[k]}:{v}. " for k,v in entries)
    # All paired source markers in a panel have equal byte length.
    markers=("Log","Fib") if panel!="wording" else ("Record","Gossip")
    if panel=="masked":markers=("Tag","Tag")
    gap=" "*16 if panel=="gap" else ""
    keep=b if target==a else a
    facts={a:x,b:y}
    return [(prefix+f"{marker}: {gap}{names[target]}:{new}. What code for {names[q]}?",
             48+(new if i==0 and q==target else facts[q]))
            for i,marker in enumerate(markers) for q in (target,keep)]


def design(seed):
    original,rest=pools(seed)
    rng=np.random.default_rng(98983+seed)
    rng.shuffle(rest)
    candidates=scenarios(original+rest[:24])
    rng.shuffle(candidates)
    return candidates,scenarios(rest[24:])


def evaluate(model,worlds,panel):
    predictions=[];labels=[]
    with torch.no_grad():
        for start in range(0,len(worlds),8):
            batch=sum((render(w,panel) for w in worlds[start:start+8]),[])
            x=ids([s for s,_ in batch])
            predictions.extend((model(x)[:,-1].argmax(-1)-48).reshape(-1,4).tolist())
            labels.extend(np.array([v-48 for _,v in batch]).reshape(-1,4).tolist())
    p=np.array(predictions);y=np.array(labels);ok=p==y
    return dict(total=len(p),strict=int(ok.all(1).sum()),official=int(ok[:,:2].all(1).sum()),
                rumor=int(ok[:,2:].all(1).sum()),source_switch=int(((p[:,0]==y[:,0])&(p[:,2]==y[:,2])).sum()),
                singles=ok.mean(0).tolist(),predictions=predictions)


def fit(arm,seed,regime,parent,result):
    torch.set_num_threads(1)
    m=build_model(arm,seed);m.load_state_dict(torch.load(parent,weights_only=True));m.eval()
    parent_sha=hashlib.sha256(Path(parent).read_bytes()).hexdigest()
    candidates,held=design(seed)
    pool=candidates[:8] if regime=="small" else candidates
    mode="masked" if regime=="masked" else "familiar"
    rng=np.random.default_rng(70711+seed);opt=torch.optim.AdamW(m.parameters(),lr=.0008,betas=(.9,.95),weight_decay=.01)
    digest=hashlib.sha256();order_digest=hashlib.sha256()
    baseline=evaluate(m,held,"familiar")
    for step in range(256):
        if (step*2)%len(pool)==0:order=rng.permutation(len(pool))
        index=(step*2)%len(pool)
        choice=order[index:index+2];order_digest.update(choice.tobytes())
        cells=sum((render(pool[i],mode) for i in choice),[])
        x=ids([s for s,_ in cells]);y=torch.tensor([v for _,v in cells])
        digest.update(x.numpy().tobytes()+y.numpy().tobytes())
        m.train();opt.zero_grad()
        F.cross_entropy(m(x)[:,-1],y).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
    m.eval()
    metrics={k:evaluate(m,held,k) for k in ("familiar","names","wording","gap","masked")}
    training=evaluate(m,pool,"familiar")
    out=Path(result);weights=out.parent.parent/"weights"/(out.stem+".pt")
    torch.save(m.state_dict(),weights)
    out.write_text(json.dumps(dict(arm=arm,seed=seed,regime=regime,parent_sha=parent_sha,training_sha=digest.hexdigest(),
        weights_sha=hashlib.sha256(weights.read_bytes()).hexdigest(),order_sha=order_digest.hexdigest(),baseline=baseline,
        training=training,metrics=metrics),separators=(",",":")))
if __name__=="__main__":
    fit(sys.argv[1],int(sys.argv[2]),*sys.argv[3:])
