"""Trained type-and-distance count baseline, with the same predicted raw-text proposals."""
import collections, json
from pathlib import Path
import numpy as np
import torch
from train import Model,doc,encode,groups,metrics,owners,predicted,read

def features(gs,tags):
    feature=[]
    for g in gs:
        types=collections.Counter((int(tags[a])-1)//2 for a,b in g)
        feature.append((types.most_common(1)[0][0],g[0][0]))
    return feature

def pairkey(u,v):
    a,p=u;b,q=v
    gap=abs(q-p)
    return a,b,int(q>p),int(gap>=8)+int(gap>=32)+int(gap>=128)

def fit(ds):
    y=collections.defaultdict(collections.Counter);n=collections.Counter()
    yback=collections.defaultdict(collections.Counter);nback=collections.Counter()
    for d in ds:
        f=features(d['groups'],d['tags'])
        entity=owners(d['groups'],d)
        rel=collections.defaultdict(set)
        for a,b,r in d['exact']:rel[a,b].add(r)
        for i,u in enumerate(f):
            for j,v in enumerate(f):
                if i==j:continue
                k=pairkey(u,v);n[k]+=1;nback[k[:2]]+=1
                rs=rel[entity[i],entity[j]]
                y[k].update(rs);yback[k[:2]].update(rs)
    out={}
    for k in n:
        base={r:c/nback[k[:2]] for r,c in yback[k[:2]].items()}
        out[k]={r:(y[k][r]+100*base[r])/(n[k]+100) for r in base}
    return out

@torch.inference_mode()
def predict(model,ds,prior,minscore=.005):
    rows=[]
    for i in range(0,len(ds),16):
        batch=ds[i:i+16];x,_=encode(batch)
        T=model(x)[1].argmax(-1).numpy()
        for tags,d in zip(T,batch):
            spans=predicted(tags,len(d['toks']));gs=groups(spans,d['toks'])
            f=features(gs,tags);own=owners(gs,d)
            ids=[a if a is not None else -k-1 for k,a in enumerate(own)]
            ok=set(ids);p={}
            for a,u in enumerate(f):
                for b,v in enumerate(f):
                    if a==b:continue
                    for r,s in prior.get(pairkey(u,v),{}).items():
                        if s>=minscore:
                            k=ids[a],ids[b],r;p[k]=max(p.get(k,0),s)
            rows.append((d,p,ids,{k for k in d['exact'] if k[0] in ok and k[1] in ok},spans))
    return rows

def main():
    torch.set_num_threads(1)
    ds,_=read();codes=sorted({r['r'] for d in ds[0] for r in d['labels']})
    all_codes=codes+sorted({r['r'] for part in ds for d in part for r in d['labels']}-set(codes))
    rel={c:i for i,c in enumerate(all_codes)}
    train,dev,test=[[doc(d,rel) for d in part] for part in ds];prior=fit(train)
    model=Model('local',len(codes)).eval()
    model.load_state_dict(torch.load('local-107.pt',map_location='cpu',weights_only=True))
    d=predict(model,dev,prior)
    best=max((metrics(d,float(c)) for c in np.linspace(.005,.5,50)),key=lambda m:m['F1'])
    del d
    m=metrics(predict(model,test,prior,best['threshold']),best['threshold'])
    Path('TYPE_PRIOR.json').write_text(json.dumps({'proposer':'local-107','dev':best,'test':m},indent=2)+'\n')
    print(json.dumps(m))
if __name__=='__main__':main()
