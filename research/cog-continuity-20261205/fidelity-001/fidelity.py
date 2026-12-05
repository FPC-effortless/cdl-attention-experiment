"""Controlled interference test on typed observed spellings; no supplied slot addresses."""
import json,statistics,time
import torch
from torch import nn
from torch.nn import functional as F

ARMS=('delta','shard','attention','slots')
SEEDS=(107,113,127)
CAP,W,KEY,VALUE=16,5,16,8
STEPS,B,N=480,24,384
PREFIX={'train':1,'heldout':6}
BYTE_STATES={'delta':512,'shard':512,'additive':512,'slots':592,'lookup':96}

def shard(name):
    # Source spelling has no stable numeric ID or pre-established table.
    # Share a fixed 4-way hash across all experiments; collisions are intentional.
    return (name.long()*name.new_tensor([1,3,1,3,1],dtype=torch.long)).sum(-1)%4

def fixtures(n,load,seed,split,bucket):
    if bucket not in ('mixed','same','cross') or load not in (8,16):raise ValueError((load,bucket))
    g=torch.Generator().manual_seed(seed)
    name=torch.randint(1,27,(n,load,W),generator=g,dtype=torch.uint8)
    name[:,:,0]=torch.randint(PREFIX[split],PREFIX[split]+5,(n,load),generator=g,dtype=torch.uint8)
    # Redraw only improbable duplicate spellings; avoid all-in-one-bank panels.
    while True:
        tags=shard(name)
        eye=torch.eye(load,dtype=torch.bool)[None]
        duplicate=((name[:,:,None]==name[:,None,:]).all(-1)&~eye).any(dim=(1,2))
        eligible=((tags[:,:,None]==tags[:,None,:])&~eye).any(-1)
        cross=(tags[:,:,None]!=tags[:,None,:]).any(-1)
        bad=duplicate|~(eligible&cross).any(-1)
        if not bad.any():break
        x=torch.randint(1,27,(int(bad.sum()),load,W),generator=g,dtype=torch.uint8)
        x[:,:,0]=torch.randint(PREFIX[split],PREFIX[split]+5,x.shape[:2],generator=g,dtype=torch.uint8)
        name[bad]=x
    idx=torch.arange(n)
    i=(torch.rand(n,load,generator=g)-(~(eligible&cross))*2).argmax(-1)
    same=tags==tags[idx,i,None];different=torch.arange(load)[None]!=i[:,None]
    well=different if bucket=='mixed' else (same&different if bucket=='same' else ~same)
    j=(torch.rand(n,load,generator=g)-(~well)*2).argmax(-1)
    a,b=name[idx,i],name[idx,j]
    val=torch.randint(8,(n,load),generator=g,dtype=torch.uint8)
    av,bv=val[idx,i],val[idx,j]
    vals=[]
    for source in (av,bv):
        v=(source+torch.randint(1,8,(n,),generator=g,dtype=torch.uint8))%8
        vals.append(v)
    x,z=vals;dx=(x.long()-av.long())%8
    y=(av.long()+1+(dx-1+torch.randint(1,7,(n,),generator=g))%7)%8
    y=y.to(torch.uint8)
    assert (y!=x).all() and (y!=av).all()
    zero=torch.zeros_like(a);vzero=torch.zeros_like(x)
    tails=[(b,z,zero,vzero),(a,x,zero,vzero),(b,z,a,x),(a,x,a,y),(a,y,a,x)]
    names=torch.stack([torch.cat([name,t[0][:,None],t[2][:,None]],1) for t in tails],1)
    values=torch.stack([torch.cat([val,t[1][:,None],t[3][:,None]],1) for t in tails],1)
    roles=torch.stack([a,b],1)[:,None].expand(-1,5,-1,-1).contiguous()
    lab=torch.stack([torch.stack(t,1) for t in ((av,z),(x,bv),(x,z),(y,bv),(x,bv))],1)
    return names,values,roles,lab

def read_slots(names,vals,q):
    match=(q[:,:,None]==names[:,None]).all(-1)&(names[:,None,:,0]!=0)
    return torch.einsum('bqs,bsv->bqv',match.to(vals.dtype),vals),match.any(-1)

def put_slot(names,vals,key,value):
    match=(names==key[:,None]).all(-1)&(names[:,:,0]!=0)
    empty=names[:,:,0]==0
    take=match|(empty&(empty.cumsum(-1)==1)&~match.any(-1,keepdim=True))
    take=take&(key[:,None,0]!=0)
    return torch.where(take[...,None],key[:,None],names),torch.where(take[...,None],value[:,None],vals),take.any(-1)

def exact(n,v,q):
    # Same observable fields; compact latest-value dictionary on raw spellings.
    b=len(n);k=torch.zeros((b,CAP,W),dtype=n.dtype,device=n.device);a=torch.zeros((b,CAP,1),dtype=v.dtype,device=v.device)
    for t in range(n.shape[1]):
        k,a,_=put_slot(k,a,n[:,t],v[:,t,None])
    hit=(q[:,:,None]==k[:,None]).all(-1)&(k[:,None,:,0]!=0)
    guess=(a[:,None,:,0]*hit).sum(-1)
    return torch.where(hit.any(-1),guess,-1)

class Fidelity(nn.Module):
    def __init__(self,arm):
        super().__init__()
        if arm not in (*ARMS,'additive'):raise ValueError(arm)
        self.arm=arm
        self.ch=nn.Embedding(27,16,padding_idx=0)
        self.proj=nn.Sequential(nn.Linear(W*16,32),nn.Tanh(),nn.Linear(32,KEY))
        self.value=nn.Embedding(8,VALUE)
        self.readout=nn.Sequential(nn.Linear(VALUE,16),nn.Tanh(),nn.Linear(16,8))
        self.beta=nn.Parameter(torch.tensor(1.))
        self.recency=nn.Parameter(torch.tensor(.035))
        self.log_scale=nn.Parameter(torch.tensor(2.0794415))
    def encode(self,name):
        z=self.proj(self.ch(name.long()).flatten(-2))
        if self.arm=='shard':
            mask=F.one_hot(shard(name),4).bool().repeat_interleave(4,dim=-1)
            z=z*mask
        return F.normalize(z,dim=-1,eps=1e-6)
    def initial(self,n):
        if self.arm=='slots':
            return (n.new_zeros((len(n),CAP,W)),self.value.weight.new_zeros((len(n),CAP,VALUE)))
        if self.arm=='attention':
            return (self.value.weight.new_zeros((len(n),0,KEY)),
                    self.value.weight.new_zeros((len(n),0,VALUE)),n.new_zeros((len(n),0),dtype=torch.bool))
        return self.value.weight.new_zeros((len(n),KEY,VALUE))
    def write(self,s,name,val):
        val=self.value(val.long())
        if self.arm=='slots':
            k,v,_=put_slot(*s,name,val)
            return k,v
        k=self.encode(name)
        p=name[:,:,0]!=0
        if self.arm=='attention':
            return tuple(torch.cat([a,b],dim=1) for a,b in zip(s,(k,val,p)))
        beta=self.beta.sigmoid()
        for t in range(name.shape[1]):
            active=p[:,t,None,None]
            h=k[:,t]
            target=val[:,t]
            if self.arm!='additive':target=target-torch.einsum('bi,biv->bv',h,s)
            s=s+beta*h[:,:,None]*target[:,None]*active
        return s
    def read(self,s,q):
        if self.arm=='slots':data=read_slots(*s,q)[0]
        elif self.arm=='attention':
            k,v,p=s
            vlen=k.shape[1]
            rec=self.recency.clamp(0,1)*torch.arange(vlen,device=k.device,dtype=k.dtype)
            scores=self.log_scale.clamp(0,4).exp()*torch.einsum('bqi,bti->bqt',self.encode(q),k)+rec
            data=scores.masked_fill(~p[:,None],-1e9).softmax(-1)@v
        else:data=torch.einsum('bqi,biv->bqv',self.encode(q),s)
        return self.readout(data)
    def roll(self,s,n,v):
        if self.arm!='slots':return self.write(s,n,v)
        vals=self.value(v.long())
        for i in range(n.shape[1]):
            k,p,_=put_slot(*s,n[:,i],vals[:,i])
            s=k,p
        return s
    def forward(self,n,v,q):
        return self.read(self.roll(self.initial(n),n,v),q)

def flat(a):return tuple(x.flatten(0,1) for x in a)

def capacity_notes(seed=130):
    # Exact pair overlap in a shared delta matrix, before learned experiments.
    g=torch.Generator().manual_seed(seed)
    h=F.normalize(torch.randn(8192,16,generator=g),dim=-1)
    team=F.normalize(torch.randn(8192,16,generator=g),dim=-1)
    a=torch.rand(8192,8,generator=g)*2-1;b=torch.rand(8192,8,generator=g)*2-1
    gains=.9
    before=gains*h[:,:,None]*a[:,None,:]
    r=lambda s:torch.einsum('bi,biv->bv',h,s)
    diff=b-torch.einsum('bi,biv->bv',team,before)
    after=before+gains*team[:,:,None]*diff[:,None,:]
    estimated=gains*(team*h).sum(-1,keepdim=True)*diff
    assert torch.allclose(r(after)-r(before),estimated,atol=6e-7,rtol=1e-6)
    mask=torch.arange(KEY)[None]<4
    a0=F.normalize(h*mask,dim=-1);a1=F.normalize(team*~mask,dim=-1)
    before0=gains*a0[:,:,None]*a[:,None,:]
    after0=before0+gains*a1[:,:,None]*b[:,None,:]
    err=(torch.einsum('bi,biv->bv',a0,after0)-torch.einsum('bi,biv->bv',a0,before0)).abs().max()
    assert float(err)==0.
    return dict(jobs=len(h),orthogonal_address_max_drift=float(err),shared_address_mean_drift=float((r(after)-r(before)).square().mean().sqrt()))

def audit():
    checked=0
    for capacity in (8,16):
        for bucket in ('same','cross'):
            p=fixtures(512,capacity,93,'heldout',bucket)
            n,v,q,y=flat(p)
            assert torch.equal(exact(n,v,q),y)
            s=shard(q[:,0])==shard(q[:,1]);assert s.all() if bucket=='same' else (~s).all()
            assert (p[-1][:,0,0]!=p[-1][:,1,0]).all()
            assert (p[-1][:,0,1]!=p[-1][:,1,1]).all()
            assert (p[-1][:,3,0]!=p[-1][:,4,0]).all()
            assert (p[-1][:,3,1]==p[-1][:,4,1]).all()
            checked+=len(n)
    n,v,q,y=flat(fixtures(8,16,43,'heldout','same'))
    assert set(n[:,:,0].unique().tolist())<=set(range(6,11))|{0}
    train=fixtures(32,8,43,'train','mixed')[0]
    assert set(train[:,:, :,0].unique().tolist())<=set(range(1,6))|{0}
    params={}
    for arm in ARMS:
        m=Fidelity(arm);a=m(n,v,q)
        F.cross_entropy(a.flatten(0,1),y.long().flatten()).backward()
        assert all(g.grad is None or g.grad.isfinite().all() for g in m.parameters())
        with torch.no_grad():
            midway=m.roll(m.initial(n),n[:,:8],v[:,:8])
            state=tuple(x.clone() for x in midway) if isinstance(midway,tuple) else midway.clone()
            b=m.read(m.roll(state,n[:,8:],v[:,8:]),q)
            assert torch.allclose(a,b,atol=2e-6,rtol=1e-6)
            p0=(n[0,0,:].clone()+15).clamp_max(26)
            before=m.roll(m.initial(n),n[:,:16],v[:,:16])
            if arm=='slots':
                keys,vec=before
                known=torch.ones_like(q) * 26
                assert not read_slots(keys,vec,known)[1].any()
                k1,v1,ok=put_slot(keys,vec,p0[None].expand(len(keys),-1),vec[:,0].neg())
                assert not ok.any() and torch.equal(k1,keys) and torch.equal(v1,vec)
        params[arm]={'allocated':sum(g.numel() for g in m.parameters()),'gradient_active':sum(g.numel() for g in m.parameters() if g.grad is not None)}
    # Check chronological reversal cannot be represented by order-blind addition.
    a=Fidelity('additive').eval()
    p=fixtures(512,16,127,'heldout','same')
    with torch.no_grad():
        st=[]
        for i in (3,4):
            nk,vk=p[0][:,i],p[1][:,i]
            st.append(a.roll(a.initial(nk),nk,vk))
        add_delta=float((st[0]-st[1]).abs().max())
        assert add_delta<1e-6
        assert (p[-1][:,3,0]!=p[-1][:,4,0]).all()
        m=Fidelity('shard').eval()
        p=fixtures(512,16,313,'heldout','cross')
        n,v,q=p[0][:,0],p[1][:,0],p[2][:,0]
        prefix=m.roll(m.initial(n),n[:,:16],v[:,:16])
        later=m.roll(prefix,n[:,16:],v[:,16:])
        retain=F.one_hot(shard(q[:,0]),4).bool().repeat_interleave(4,-1)
        assert torch.equal(prefix[retain],later[retain])
    return dict(chronological_reversal_pairs=512,additive_max_roundoff=add_delta,
                sharded_cross_bank_unrelated_writes_preserved=512,
                verified_same_input_dictionary_views=checked,parameters=params,exact_resume_numeric_tolerance=True,
                logical_state_bytes=BYTE_STATES,interference_identity=capacity_notes())

@torch.inference_mode()
def score(net,data):
    n,v,q,y=data
    oks=torch.cat([net(*flat((a,b,c))).argmax(-1).reshape(-1,5,2)==d for a,b,c,d in zip(*(x.split(48) for x in data))])
    return dict(strict=int(oks.all(dim=(1,2)).sum()),correct_by_view_role=oks.sum(0).tolist(),
                protects_original_target=int(oks[:,0,0].sum()),protects_other_after_target_update=int(oks[:,1,1].sum()),
                ordered_revisions_both_roles=int(oks[:,3:].all(dim=(1,2)).sum()),n=len(y))

@torch.inference_mode()
def bench(net,data):
    n,v,q,_=data;rows={}
    for batch in (1,32,128):
        z=tuple(x[:batch,0].contiguous() for x in (n,v,q))
        f=exact if net is None else net
        for _ in range(8):f(*z)
        torch.cuda.synchronize();wall=[]
        for _ in range(9):
            t=time.perf_counter()
            for __ in range(15):f(*z)
            torch.cuda.synchronize();wall.append((time.perf_counter()-t)*1000/15)
        rows[batch]=dict(median_ms=statistics.median(wall),samples_ms=wall)
    return rows

def run(log=print):
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(1)
    tests={(l,c):tuple(a.cuda() for a in fixtures(N,l,58039+l,'heldout',c)) for l in (8,16) for c in ('same','cross')}
    rows=[]
    for i,seed in enumerate(SEEDS):
        training=[tuple(a.cuda() for a in fixtures(STEPS//2*B,L,seed+211+L,'train','mixed')) for L in (8,16)]
        # Alternate loads under identical inputs for every trainable model.
        for arm in ARMS[i:]+ARMS[:i]:
            torch.manual_seed(seed);m=Fidelity(arm).cuda()
            opt=torch.optim.AdamW(m.parameters(),lr=.003)
            for it in range(STEPS):
                z=tuple(x[it//2*B:it//2*B+B] for x in training[it%2])
                p=m(*flat(z[:3]));loss=F.cross_entropy(p.flatten(0,1),flat(z[3:])[0].long().flatten())
                opt.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
            m.eval()
            row=dict(seed=seed,arm=arm,test={f'{l}_{c}':score(m,t) for (l,c),t in tests.items()},timing=bench(m,tests[(16,'same')]))
            rows.append(row);log(json.dumps(dict(seed=seed,arm=arm,completed=len(rows),at16_shard_collision=row['test']['16_same']['strict'])))
    return dict(protocol='COG-FIDELITY-001',rows=rows,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                n=N,steps=STEPS,batch=B,lookup_timing=bench(None,tests[(16,'same')]),
                logical_state_bytes=BYTE_STATES|{'attention_at_8_max':10*97,'attention_at_16_max':18*97})

if __name__=='__main__':
    torch.set_num_threads(1)
    print(json.dumps(audit(),indent=2))
