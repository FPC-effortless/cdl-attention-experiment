"""Paired, frozen-state branch evaluation. Probe outputs never enter the native model."""
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import torch

here=Path(__file__).resolve().parent
for name in ("cog-english-acquisition-008","cog-fact-diagnosis-003"):
    sys.path.insert(0,str(here.parent/name))
from curve import NAMES, build_model, ids, pools, render
from trace_fault import get_state, patch, probe

CONDITIONS=("before","delay","record","rumor")


def pairs(world,level):
    row=render(world,"two" if level=="before" else level,NAMES)
    return [row[i][0].split("What code")[0] for i in (0,2)]


def decoding(features,y,keys,positions,folds,reference=None):
    source=features if reference is None else reference
    def predict(groups,shuffle=False):
        prediction=np.zeros_like(y)
        rng=np.random.default_rng(9175)
        for f in range(6):
            for k in np.unique(groups):
                tr=(folds!=f)&(groups==k);te=(folds==f)&(groups==k)
                if not te.any():continue
                target=y[tr].copy()
                if shuffle:rng.shuffle(target)
                prediction[te]=probe(source[tr],features[te],target,y[te])
        return dict(single=float((prediction==y).mean()),grids=int((prediction==y).reshape(-1,4).all(1).sum()))
    return {"name":predict(keys),"position":predict(positions),"shuffled":predict(keys,True)}

@torch.inference_mode()
def assay(model,arm,seed):
    training,held=pools(seed)
    worlds=training+held
    folds=np.repeat(np.random.default_rng(7041).permutation(72)%6,4)
    keys=np.array([q for a,b,*_ in worlds for q in (a,b,a,b)])
    positions=np.array([q^w[4] for w in worlds for q in (0,1,0,1)])
    y=np.array([v for _,_,x,z,_,_ in worlds for v in (x,z,z,x)])
    features={};scores={};parity=0.;cache_error=0.
    def add(table,label,value):table.setdefault(label,[]).append(value)
    for start in range(0,len(worlds),8):
        group=worlds[start:start+8];prefix=[s for w in group for s in pairs(w,"before")]
        _,base,_=model(ids(prefix),features=True)
        states={"before":base}
        for cond in CONDITIONS[1:]:
            total=[s for w in group for s in pairs(w,cond)]
            suffix=[s[len(t):] for s,t in zip(total,prefix)]
            assert all(s.startswith(t) for s,t in zip(total,prefix))
            _,st,_=model(ids(suffix),state=base,features=True)
            states[cond]=st
            if arm=="GQA":
                for kv1,kv2 in zip(base[0],st[0]):
                    for old,new in zip(kv1,kv2):
                        cache_error=max(cache_error,float((old-new[:,:,:old.shape[2]]).abs().max()))
        for cond,st in states.items():
            if arm!="GQA":
                if arm=="C":
                    parts={p:get_state(st,p) for p in ("fast","protected","background","slow")}
                    parts["combined"]=torch.cat(list(parts.values()),1)
                else:parts={"combined":torch.cat([h.transpose(0,1).flatten(1) for h in st[0]],1)}
                for part,v in parts.items():add(features,(cond,part),np.repeat(v.numpy(),2,axis=0))
        candidates=dict(states)
        if arm=="C":
            for cond in ("record","rumor"):
                for p in ("fast","protected","background","slow","tail"):
                    candidates[cond+"+"+p]=patch(states[cond],states["delay"],p)
        for label,st in candidates.items():
            pred=[]
            for q in (0,1):
                qs=[f"What code for {NAMES[w[q]]}?" for w in group for _ in range(2)]
                z=model(ids(qs),state=st,features=True)[0][:,-1]
                if start==0 and label in CONDITIONS:
                    history=[s for w in group for s in pairs(w,label)]
                    direct=model(ids([a+b for a,b in zip(history,qs)]))[:,-1]
                    parity=max(parity,float((direct-z).abs().max()))
                pred.append(z.numpy())
            add(scores,label,np.stack(pred,1).reshape(-1,288))
    assert parity<0.002 and cache_error==0
    results={};flags={}
    for k,s in scores.items():
        z=np.concatenate(s);h=z.argmax(1)-48;correct=(h==y).reshape(-1,4)
        alt=y.reshape(-1,4)[:,[1,0,3,2]].flatten()
        margin=(z[np.arange(len(y)),48+y]-z[np.arange(len(y)),48+alt]).reshape(-1,4).mean(1)
        results[k]=dict(held_grids=int(correct[8:].all(1).sum()),held_single=float(correct[8:].mean()),held_margin=float(margin[8:].mean()),pred=h.reshape(-1,4)[8:].tolist())
        flags[k]=correct[8:].all(1)
    transitions={k:dict(lost=int((flags["delay"]&~flags[k]).sum()),gained=int((~flags["delay"]&flags[k]).sum())) for k in ("record","rumor")}
    features={k:np.concatenate(v) for k,v in features.items()}
    reads={}
    for (cond,part),x in features.items():
        reads[cond+"/"+part]=decoding(x,y,keys,positions,folds)
    return dict(parity=parity,cache_error=cache_error,native=results,transitions=transitions,probes=reads,probe_grids=len(worlds))

if __name__=="__main__":
    arm,s,level,weights,out=sys.argv[1:];s=int(s);torch.set_num_threads(1)
    model=build_model(arm,s);model.load_state_dict(torch.load(weights,weights_only=True));model.eval()
    result=assay(model,arm,s)
    result.update(arm=arm,seed=s,training=level,sha256=hashlib.sha256(Path(weights).read_bytes()).hexdigest())
    Path(out).write_text(json.dumps(result,separators=(",",":")))
