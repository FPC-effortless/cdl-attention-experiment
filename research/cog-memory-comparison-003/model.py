"""Extend native COG memory reads while retaining its original write recurrences."""
from pathlib import Path
import copy,sys
import torch
from torch import nn
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
REFERENCE=next(p for p in (HERE.parent/'cog040_native_sparse_impl',HERE.parent/'cog-native-sparse-001') if p.is_dir())
sys.path.insert(0,str(REFERENCE))
from checkpoint_adapter import load_reference, DEFAULT_CHECKPOINT, hidden, state_bytes, leaves
from multiread import delta_multi, soft_slot_reads
from comparison import MemoryComparison

def hard(p):
    q=F.one_hot(p.argmax(-1),p.size(-1)).to(p.dtype)
    return q+(p-p.detach())

class CompareLayer(nn.Module):
    """Same writes/state shape; bounded extra reads feed the current residual.

    Changes enter after the existing memory mix and before its FFN. They never
    feed back into this layer's current-token writes. Later layers receive the
    changed residual normally. Existing local hard-role gates are retained on
    the old path; the added read path can access both banks simultaneously.
    """
    def __init__(self,base,mode='pairs',pair_set='all',seed=41040):
        super().__init__();self.base=base;self.mode=mode
        # Source functions belong to the audited width-specific original module.
        self.scan=base.forward.__func__.__globals__['scan']
        self.delta=base.forward.__func__.__globals__['delta']
        kwargs={'device':base.inp.weight.device,'dtype':base.inp.weight.dtype}
        rng_devices=[] if base.inp.weight.device.type!='cuda' else [base.inp.weight.device.index]
        with torch.random.fork_rng(devices=rng_devices):
            torch.random.default_generator.manual_seed(seed)
            if rng_devices:
                with torch.cuda.device(base.inp.weight.device):torch.cuda.manual_seed(seed)
            if mode=='joint':
                self.joint_out=nn.Linear(64,64,bias=False,**kwargs)
                nn.init.zeros_(self.joint_out.weight)
                self.comparison=None
            else:
                self.comparison=MemoryComparison(mode=mode,pair_set=pair_set,**kwargs)
                self.joint_out=None
        self.train(base.training)

    def forward(self,h,ax,payload_map,state=None,side=None):
        b=self.base;typ,key,val=ax
        role=typ.softmax(-1);addr=key.softmax(-1);a=hard(addr);rp=hard(role)
        w=rp[...,1:2]+rp[...,3:4];rd=rp[...,2:3];gate=w*a
        u=b.norm(h);z,g=b.inp(u).chunk(2,-1)
        g=.5+.49*g.sigmoid()
        g=g.unflatten(-1,(32,2)).mean(-1,keepdim=True).expand(*g.shape[:-1],32,2).flatten(-2)
        r,rs=self.scan(z.tanh(),g,None if state is None else state[0])
        s=h.new_zeros(h.size(0),32,32) if state is None else state[1]
        slot,bg=s[:,:8,:8],s[:,8:]
        payload=payload_map(val.softmax(-1)).tanh();v=payload*rp[...,1:2]
        zz=v.unsqueeze(-2).expand(-1,-1,8,-1);aa=(1-gate).unsqueeze(-1).expand_as(zz)
        if not self.training:
            batch,t=h.shape[:2]
            idx=((torch.arange(t,device=h.device)[None,:,None]+1)*gate.long()).cummax(1).values
            src=torch.cat([slot[:,None],zz],1)
            seq=src.gather(1,idx[...,None].expand(-1,-1,-1,8));ns=seq[:,-1].clone()
        else:
            seq,ns=self.scan(zz.flatten(-2),aa.flatten(-2),slot.flatten(-2))
            seq=seq.unflatten(-1,(8,8));ns=ns.unflatten(-1,(8,8))
        slot_read=(a.unsqueeze(-1)*seq).sum(-2)
        k=F.normalize(b.address(u)[...,8:],dim=-1)
        q=F.normalize(b.readaddr(u)[...,8:],dim=-1)
        vbg=b.payload(u).tanh();beta=b.write(u).squeeze(-1).sigmoid().square()*rp[...,0]
        if self.comparison is None:
            mb,nb=self.delta(k,vbg,q,beta,bg)
            addition=self.joint_out(torch.cat((F.pad(slot_read,(0,24)),mb),dim=-1))
        else:
            c=self.comparison.context(u,r)
            queries,slot_prob=self.comparison.queries(c)
            all_queries=torch.cat((q.unsqueeze(-2),queries),dim=-2)
            reads,nb=delta_multi(k,vbg,all_queries,beta,bg)
            mb=reads[:,:,0]
            table=self.comparison.assemble(reads[:,:,1:],soft_slot_reads(seq,slot_prob))
            addition=self.comparison.combine(table,c)
        msg=F.pad(slot_read*(rd+w),(0,24))+mb*rp[...,0:1]
        out=r+b.combine(u+r).sigmoid()*b.direct(msg)
        if side is not None:out=out+side
        h=h+b.out(out)
        h=h+addition
        h=h+b.ff(b.norm2(h))
        return h,(rs,torch.cat((F.pad(ns,(0,24)),nb),1))

def extend(base,mode='pairs',pair_set='all',seed=41040):
    model=copy.deepcopy(base)
    for i,layer in enumerate(model.core.blocks):
        model.core.blocks[i]=CompareLayer(layer,mode,pair_set,seed+i)
    return model

def wider_control(base,target_parameters,seed=42040):
    """Widen existing FFNs; zero extra output columns preserve checkpoint function."""
    model=copy.deepcopy(base)
    current=sum(p.numel() for p in model.parameters())
    extra=max(0,round((target_parameters-current)/(2*129)))
    device=model.core.emb.weight.device
    rng_devices=[] if device.type!='cuda' else [device.index]
    with torch.random.fork_rng(devices=rng_devices):
        torch.random.default_generator.manual_seed(seed)
        if rng_devices:
            with torch.cuda.device(device):torch.cuda.manual_seed(seed)
        for layer in model.core.blocks:
            old=layer.ff;f=1690+extra
            kw={'device':old[0].weight.device,'dtype':old[0].weight.dtype}
            new=nn.Sequential(nn.Linear(64,f,**kw),nn.GELU(),nn.Linear(f,64,**kw))
            with torch.no_grad():
                new[0].weight[:1690].copy_(old[0].weight);new[0].bias[:1690].copy_(old[0].bias)
                new[2].weight[:,:1690].copy_(old[2].weight);new[2].weight[:,1690:].zero_()
                new[2].bias.copy_(old[2].bias)
            new.train(old.training);layer.ff=new
    return model

def build_variants(base,seed=41040):
    models={'original':base}
    for mode in ['joint','pooled','linear','independent','pairs']:
        models[mode]=extend(base,mode,seed=seed)
    models['pairs_cycle']=extend(base,'pairs',pair_set='cycle',seed=seed)
    models['wider']=wider_control(base,sum(p.numel() for p in models['pairs'].parameters()),seed+1000)
    return models
