"""Trace real-document archive selection under partitioning. CPU diagnostics, not a bypass."""
import argparse, hashlib,inspect, io, json, random,textwrap
from collections import defaultdict
from pathlib import Path
import torch
from torch.nn import functional as F
from model import GQA,build
from train import load,batch

def train_step(mode, corpus, length):
    net=build(mode).cpu()
    x,y=batch(corpus,random.Random(17),length,1,torch.device("cpu"))
    opt=torch.optim.AdamW(net.parameters(),lr=3e-4,foreach=False,fused=False)
    loss=F.cross_entropy(net(x).flatten(0,1),y.flatten())
    loss.backward();opt.step()
    return net.eval()

def summary(a,b,threshold=.0005):
    diff=(a.float()-b.float()).abs().amax(-1).squeeze(0)
    nz=(diff>threshold).nonzero().flatten()
    return {"max_abs":float(diff.max()), "max_token":int(diff.argmax()),
            "above_threshold_tokens":len(nz),"first_above_threshold":int(nz[0]) if len(nz) else None}

class Recorder:
    def __init__(self, net,length):
        self.net=net; self.length=length
        self.ids={id(blk):i for i,blk in enumerate(net.blocks) if isinstance(blk,GQA)}
        self.handles=[]
        self.trace_reset()
        original=GQA.recall_attention
        src=textwrap.dedent(inspect.getsource(original))
        needle="ids = score.topk(n,dim=-1).indices"
        if src.count(needle)!=1:
            raise ValueError("assisted routing source changed; diagnostic needs review")
        self.original=original
        ns=dict(original.__globals__)|{"record_choice":self.record_choice}
        exec(src.replace(needle,needle+"\n        ids = record_choice(self,score,ids)"),ns)
        GQA.recall_attention=ns[original.__name__]
        self.handles.append(net.local.register_forward_hook(self.mark_frontend))
        for i,blk in enumerate(net.blocks):
            self.handles.append(blk.register_forward_hook(self.mark_block(i)))
            if isinstance(blk,GQA):
                self.handles.append(blk.register_forward_pre_hook(self.mark_abs_position))

    def trace_reset(self,forced=None):
        self.blocks=defaultdict(list); self.frontend=[]
        self.routes=defaultdict(dict);self.positions={};self.forced=forced

    def mark_abs_position(self,m,args):
        state=args[1] if len(args)>1 else None
        pos=0 if state is None else state["pos"]
        self.positions[id(m)]=max(pos,(m.recent+1)*m.block)

    def mark_frontend(self,m,args,value):
        ty,key,_=value[2]
        self.frontend.append(torch.stack((ty.softmax(-1).argmax(-1),
                                          key.softmax(-1).argmax(-1)),-1).cpu())

    def mark_block(self,i):
        def collect(block,args,res):
            self.blocks[i].append(res[0].detach().cpu())
        return collect

    def record_choice(self,blk,score,idx):
        layer=self.ids[id(blk)]
        start=self.positions[id(blk)]; t=score.size(1);n=idx.size(-1)
        assert start+t<=self.length
        self.positions[id(blk)] = start+t
        order=score.topk(min(n+1,score.size(-1)),dim=-1).values
        for offset in range(t):
            at=start+offset
            margin=None if score.size(-1)<=n else float(order[0,offset,n-1]-order[0,offset,n])
            self.routes[layer][at]={"ids":idx[0,offset].tolist(),"margin":margin,
                                     "bank_size":score.size(-1)}
        if self.forced is not None:
            return torch.tensor([[self.forced[layer][start+j]["ids"] for j in range(t)]],
                                dtype=idx.dtype,device=idx.device)
        return idx

    def export(self):
        return dict(routes=dict(self.routes),frontend=torch.cat(self.frontend,1),
                    blocks={i:torch.cat(v,1) for i,v in self.blocks.items()})

    def close(self):
        GQA.recall_attention=self.original
        for handle in self.handles:handle.remove()

@torch.no_grad()
def panel(m,x,cut,force_ids=None):
    r=Recorder(m,x.size(1))
    try:
        if cut is None:
            y,_=m(x,carry=True)
        else:
            r.trace_reset(force_ids)
            l,ls=m(x[:,:cut],carry=True)
            buf=io.BytesIO();torch.save(ls,buf);buf.seek(0)
            stored=torch.load(buf,weights_only=True)
            z,_=m(x[:,cut:],stored,True)
            y=torch.cat((l,z),1)
        doc=r.export()
        return y,doc
    finally:
        r.close()

def run(mode, train, valid, length):
    m=train_step(mode,train,length)
    x,_=batch(valid,random.Random(83),length,1,torch.device("cpu"))
    cut=length//2+3
    y,base=panel(m,x,None)
    s,seg=panel(m,x,cut)
    result={"mode":mode,"cut":cut,"validation_window_sha256":hashlib.sha256(bytes(x[0].tolist())).hexdigest(),
            "canonical_logits":summary(y,s),"layer_deltas":{i:summary(z,seg["blocks"][i]) for i,z in base["blocks"].items()}}
    result["canonical_logit_argmax_mismatch_count"]=int(y.argmax(-1).ne(s.argmax(-1)).sum())
    result["front_end_hard_role_address_flip_time_indices"]=[
        base["frontend"][0,:,i].ne(seg["frontend"][0,:,i]).nonzero().flatten().tolist() for i in (0,1)]
    assert set(base["routes"])==set(seg["routes"])
    delta=[]
    for i,rows in sorted(base["routes"].items()):
        assert set(rows)==set(seg["routes"][i])
        for t,b in rows.items():
            z=seg["routes"][i][t]
            assert b["bank_size"]==z["bank_size"]
            if sorted(b["ids"])!=sorted(z["ids"]):
                delta.append({"layer":i,"token":t,"full":b,"partitioned":z})
    result["route_membership_changes"]=delta
    if delta:
        forced,forcetrace=panel(m,x,cut,base["routes"])
        result["same_full_route_counterfactual"]={"logits":summary(y,forced),
            "argmax_mismatch_count":int(y.argmax(-1).ne(forced.argmax(-1)).sum()),
            "layer_deltas":{i:summary(z,forcetrace["blocks"][i]) for i,z in base["blocks"].items()}}
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--train",required=True);p.add_argument("--valid",required=True);p.add_argument("--out",required=True)
    p.add_argument("--context",type=int,default=4096);p.add_argument("--modes",nargs="+",choices=("hybrid_assisted","hybrid_fifo"),
                   default=("hybrid_assisted","hybrid_fifo"))
    a=p.parse_args()
    if a.context<=2624:raise ValueError("not long enough for archive eviction")
    corpus=load(a.train,a.context);valid=load(a.valid,a.context)
    if corpus[1]&valid[1]:raise ValueError("document overlap")
    rows=[]
    for arm in a.modes:
        r=run(arm,corpus,valid,a.context);rows.append(r)
        print(json.dumps(r),flush=True)
        Path(a.out).write_text(json.dumps({"scope":"diagnostic; not admission","rows":rows},indent=2))
