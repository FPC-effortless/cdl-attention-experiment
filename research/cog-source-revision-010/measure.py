"""Frozen authoritative revision versus matched rumor, with causal write-strength interventions."""
import hashlib
import json
from pathlib import Path
import sys
import torch
import numpy as np
from torch.nn import functional as F

for folder in ("cog-frozen-branches-009","cog-english-acquisition-008","cog-fact-diagnosis-003"):
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent/folder))
from assay import NAMES, ids, build_model, pools, pairs


def episodes(seed):
    _,held=pools(seed)
    for world in held:
        a,b,x,y,_,_=world
        for i,prefix in enumerate(pairs(world,"before")):
            digits=(x,y) if i==0 else (y,x)
            for j in (0,1):
                for new in sorted(set(range(4))-set(digits)):
                    yield prefix,NAMES[(a,b)[j]],NAMES[(a,b)[1-j]],digits[j],digits[1-j],new


def geometry(model,tokens,tail):
    h,_,aux=model.parent.local(tokens,model.parent.core.emb,tail)
    layer=model.parent.core.blocks[0];u=layer.norm(h)
    k=F.normalize(layer.address(u)[...,8:],dim=-1)
    q=F.normalize(layer.readaddr(u)[...,8:],dim=-1)
    background=(aux[0].argmax(-1)==0)
    rate=layer.write(u).squeeze(-1).sigmoid().square()*background
    return k,q,layer.payload(u).tanh(),rate,background


def replace_bg(state,bg):
    h,bank=state[0][0]
    first=(h,torch.cat([bank[:,:8],bg],1))
    return [first,*state[0][1:]],*state[1:]


@torch.inference_mode()
def measure(model,arm,seed):
    rows=list(episodes(seed));pred={};geo={};parity=0.;err=0.
    def save(table,key,v):table.setdefault(key,[]).extend(v.tolist())
    for start in range(0,len(rows),32):
        g=rows[start:start+32]
        p=ids([r[0] for r in g]);_,base,_=model(p,features=True)
        qs=[ids([f"What code for {r[j]}?" for r in g]) for j in (1,2)]
        captured={}
        for source in ("blank","Log","Fib"):
            suffix=["---: ---:-. " if source=="blank" else f"{source}: {r[1]}:{r[5]}. " for r in g]
            sx=ids(suffix)
            _,pre,_=model(sx[:,:9],state=base,features=True)
            _,post,_=model(sx[:,9:10],state=pre,features=True)
            if arm=="C" and source!="blank":
                k,_,v,rate,_=geometry(model,sx[:,9:10],pre[1])
                k=k[:,0];v=v[:,0];rate=rate[:,0]
                old=pre[0][0][1][:,8:]
                residual=v-(k[:,None,:]@old).squeeze(1)
                delta=rate[:,None,None]*k[:,:,None]*residual[:,None,:]
                measured=post[0][0][1][:,8:]-old
                err=max(err,float((measured-delta).abs().max()))
                captured[source]=(k,v,rate,measured)
                # Inspect where the original two records wrote their digits.
                pk,_,_,pr,_=geometry(model,p,None)
                namepos=torch.tensor([[r[0].index(r[j]+":")+4 for j in (1,2)] for r in g])
                idx=torch.arange(len(g))
                for j,name in enumerate(("target","other")):
                    oldkey=pk[idx,namepos[:,j]]
                    save(geo,source+"/cos_"+name,(oldkey*k).sum(-1))
                    save(geo,source+"/initial_rate_"+name,pr[idx,namepos[:,j]])
                save(geo,source+"/rate",rate)
                save(geo,source+"/delta_norm",measured.flatten(1).norm(dim=1))
            scales=(0.,.5,1.) if arm=="C" and source!="blank" else (1.,)
            for scale in scales:
                state=post
                if scale!=1:
                    old=pre[0][0][1][:,8:]
                    state=replace_bg(post,old+scale*(post[0][0][1][:,8:]-old))
                _,st,_=model(sx[:,10:],state=state,features=True)
                ans=[]
                for j,q in enumerate(qs):
                    logits=model(q,state=st,features=True)[0][:,-1]
                    ans.append(logits.argmax(-1)-48)
                    if start==0 and scale==1:
                        direct=model(torch.cat([p,sx,q],1))[:,-1]
                        parity=max(parity,float((direct-logits).abs().max()))
                    if arm=="C" and source!="blank" and scale==1:
                        _,read,_,_,active=geometry(model,q,st[1])
                        dots=(read*k[:,None,:]).sum(-1)
                        save(geo,source+"/max_active_read_overlap_"+str(j),(dots.abs()*active).amax(1))
                save(pred,source+str(scale),torch.stack(ans,1))
        if arm=="C":
            for j,key in enumerate(("key","payload","rate","delta")):
                left=captured["Log"][j];right=captured["Fib"][j]
                save(geo,"log_fib_maxdiff_"+key,(left-right).abs().reshape(len(g),-1).amax(1))
    assert parity<.002 and err<1e-5
    return dict(rows=[list(r[1:]) for r in rows],pred=pred,geometry={k:dict(mean=np.mean(v),min=min(v),max=max(v)) for k,v in geo.items()},parity=parity,delta_error=err)

if __name__=="__main__":
    arm,seed,training,weights,archive,out=sys.argv[1:];seed=int(seed)
    torch.set_num_threads(1);blob=Path(weights).read_bytes()
    sha=hashlib.sha256(blob).hexdigest();assert sha==json.loads(Path(archive).read_text())["sha256"]
    model=build_model(arm,seed);model.load_state_dict(torch.load(weights,weights_only=True));model.eval()
    d=measure(model,arm,seed);d.update(arm=arm,seed=seed,training=training,sha=sha)
    Path(out).write_text(json.dumps(d,separators=(",",":")))
