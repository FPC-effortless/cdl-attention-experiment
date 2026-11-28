"""Can a name-conditioned offline reader recover the two original values?"""
from pathlib import Path
import json
import sys
import numpy as np
import torch
from trace_path import build_model,data,format_episode,ids
from trace_fault import probe

def extract(w):
    a,b,x,y=w[:4]
    text=format_episode(w,0)[0][0].split("What code")[0].rsplit(". ",2)[0]+". "
    return text,{a:x,b:y}

@torch.inference_mode()
def features(model,prefixes):
    parts=[]
    for i in range(0,len(prefixes),16):
        _,st,_=model(ids(prefixes[i:i+16]),features=True)
        parts.append(st[0][0][1][:,8:].flatten(1).numpy())
    return np.concatenate(parts)

def read(seed,fold,previous,root):
    train,held=data(seed);t=dict(map(extract,train));h=dict(map(extract,held))
    assert not set(t).intersection(h)
    model=build_model("C",seed)
    model.load_state_dict(torch.load(previous/"weights"/f"C-{seed}-{fold}.pt",weights_only=True));model.eval()
    a,b=features(model,list(t)),features(model,list(h))
    pred={p:{} for p in h}; shuffled=[{p:{} for p in h} for _ in range(99)]
    for name in range(4):
        train_ix=[i for i,y in enumerate(t.values()) if name in y]
        test_ix=[i for i,y in enumerate(h.values()) if name in y]
        labels=np.array([y[name] for y in t.values() if name in y])
        truth=np.array([y[name] for y in h.values() if name in y])
        test_keys=[p for p,y in h.items() if name in y]
        rng=np.random.default_rng(17013+name)
        for dst,ys in [(pred,labels)]+[(dst,rng.permutation(labels)) for dst in shuffled]:
            values=probe(a[train_ix],b[test_ix],ys,truth)
            for p,v in zip(test_keys,values):dst[p][name]=int(v)
    record=json.loads((root/"results"/f"{seed}-{fold}.json").read_text())
    out=[]
    for r in record["rows"]:
        p,y=extract(held[r["world"]])
        out.append(dict(group=r["group"],correct=pred[p]==y,shuffled=[int(z[p]==y) for z in shuffled],
                        native=r["before"]==r["truth"][2:]))
    return dict(unique_training=len(t),unique_evaluation=len(h),rows=out)
if __name__=="__main__":
    torch.set_num_threads(1)
    prev,root=map(Path,sys.argv[1:]);results={}
    for seed in (9731,9743,9769):
        for fold in ("even","odd"): results[f"{seed}-{fold}"]=read(seed,fold,prev,root)
    (root/"originals.json").write_text(json.dumps(results,separators=(",",":")))
