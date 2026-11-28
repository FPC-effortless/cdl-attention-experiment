"""Complementary source-family x target-name holdouts with paired fact configurations."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import torch
from torch.nn import functional as F

for directory in ("cog-source-training-011","cog-english-acquisition-008","cog-fact-diagnosis-003"):
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent/directory))
from fit import NAMES,build_model,ids,render,design

FAMILIES=(("File","Tale"),("Fact","Myth"),("Seal","Hoax"),("Deed","Fibs"))
FOLDS=("even","odd","full")

def format_episode(w,f):
    original=render(w,"familiar")
    result=[]
    for i,(text,value) in enumerate(original):
        prefix,line=text.rsplit(". ",2)[:2]
        question=text.rsplit(". ",1)[1]
        marker=FAMILIES[f][int(i>=2)]
        result.append((prefix+". "+marker+line[3:]+". "+question,value))
    return result

def data(seed):
    train,held=design(seed)
    rng=np.random.default_rng(19012+seed)
    def balanced(worlds,n):
        worlds=list(worlds);rng.shuffle(worlds)
        return [w for k in range(4) for w in [v for v in worlds if v[5]==k][:n]]
    return balanced(train,16),balanced(held,24)

def parity(w,f):return (w[5]+f)%2

def order(train,fold,seed):
    rng=np.random.default_rng(73012+seed)
    for epoch in range(8):
        perm=rng.permutation(len(train))
        for ix in perm:
            w=train[ix]
            visit=epoch%4
            # All conditions visit each identical underlying episode once per epoch.
            f=(visit+int(ix))%4 if fold=="full" else (2*((visit+int(ix))%2)+(w[5]+int(fold=="odd"))%2)
            yield int(ix),int(f)

@torch.inference_mode()
def evaluate(m,worlds):
    rows=[(w,f) for w in worlds for f in range(4)]
    pred=[]
    for start in range(0,len(rows),8):
        cells=sum((format_episode(w,f) for w,f in rows[start:start+8]),[])
        z=m(ids([x for x,y in cells]))[:,-1].argmax(-1)-48
        pred.extend(z.reshape(-1,4).tolist())
    return pred

def fit(arm,seed,fold,parent,digest_file,out):
    torch.set_num_threads(1)
    digest=hashlib.sha256(Path(parent).read_bytes()).hexdigest()
    assert digest==json.loads(Path(digest_file).read_text())["weights_sha"]
    model=build_model(arm,seed)
    model.load_state_dict(torch.load(parent,weights_only=True))
    train,held=data(seed);schedule=list(order(train,fold,seed))
    opt=torch.optim.AdamW(model.parameters(),lr=.0008,betas=(.9,.95),weight_decay=.01)
    digest_data=hashlib.sha256();model.eval()
    baseline=evaluate(model,held)
    for step in range(256):
        cells=sum((format_episode(train[ix],f) for ix,f in schedule[2*step:2*step+2]),[])
        x=ids([s for s,_ in cells]);y=torch.tensor([v for _,v in cells])
        digest_data.update(x.numpy().tobytes()+y.numpy().tobytes())
        model.train();opt.zero_grad()
        F.cross_entropy(model(x)[:,-1],y).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
    model.eval();p=Path(out)
    weight=p.parent.parent/"weights"/(p.stem+".pt")
    torch.save(model.state_dict(),weight)
    r=dict(arm=arm,seed=seed,fold=fold,parent_sha=digest,training_sha=digest_data.hexdigest(),
           weights_sha=hashlib.sha256(weight.read_bytes()).hexdigest(),baseline=baseline,
           practiced_facts=evaluate(model,train),fresh_facts=evaluate(model,held))
    p.write_text(json.dumps(r,separators=(",",":")))
if __name__=="__main__":
    fit(sys.argv[1],int(sys.argv[2]),*sys.argv[3:])
