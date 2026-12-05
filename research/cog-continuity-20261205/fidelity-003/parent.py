"""Resolve episode-local aliases before committing a single bounded overwrite."""
import json, random, re, statistics, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
CAP,W,P,T = 16, 6, 2, 16
SEEDS=(107,113,127)
ARMS=('pooled','token')
PANELS=('literal','alias','near','reworded')
STEPS,B,N=480,24,384
TRAIN=('{} uses {}','{} goes by {}')
TEST=('{} is the name used by {}','{} is a name for {}')
DECOY=('{} was seen nearby','{} is on a list')
LETTERS='abcdefghijklmnopqrstuvwxyz'
DROP=-1

def pack(word):
    ids=[ord(c)-96 for c in word] if word!='.' else [27]
    assert 0<len(ids)<=W and all(1<=x<=27 for x in ids)
    return ids+[0]*(W-len(ids))

def encode(text):
    words=re.findall('[a-z]+|[.]',text)
    assert len(words)<=T
    return [pack(w) for w in words]+[[0]*W]*(T-len(words))

def interpret(packet):
    entries={}
    for string in packet:
        for c in string.split('.'):
            rule=re.fullmatch(r'([a-z]+) (?:uses|goes by) ([a-z]+)',c.strip())
            inv=re.fullmatch(r'([a-z]+) is (?:the name used by|a name for) ([a-z]+)',c.strip())
            if rule:entries[rule[2]]=rule[1]
            if inv:entries[inv[1]]=inv[2]
    return entries

def world(r,panel):
    train=panel=='train'; near=panel=='near' or (train and r.random()<.3)
    initial='pqrs' if train else 'tuvw'
    used=set()
    def new(near_to=''):
        while True:
            x=near_to[:-1]+r.choice(LETTERS) if near_to else r.choice(initial)+''.join(r.choices(LETTERS,k=4))
            if x not in used:used.add(x);return x
    a=new(); b=new(a if near else '')
    x=new(); y=new(x if near else ''); other=new()
    stub=[a,b,other]+[new() for _ in range(CAP-3)]
    r.shuffle(stub)
    old=[r.randrange(8) for _ in stub]
    # Common replacement never equals any existing value, to make every possible
    # committed address observable through its changed state entry.
    replacement=r.randrange(8)
    old=[z if z!=replacement else (z+1)%8 for z in old]
    rev=panel=='reworded'; style=[r.randrange(2) for _ in range(P)]
    slotorder=[0,1];r.shuffle(slotorder)
    rs=[r.randrange(2) for _ in range(P)];lead=[r.randrange(2) for _ in range(P)]
    def rec(swap):
        raws=[]
        for j in slotorder:
            owner=[a,b][j^swap];decoy=[a,b][1^j^swap];alias=[x,y][j]
            sent=(TEST if rev else TRAIN)[style[j]].format(alias,owner) if rev else TRAIN[style[j]].format(owner,alias)
            distracting=DECOY[rs[j]].format(decoy)
            raws.append((distracting+'. '+sent+'.') if lead[j] else (sent+'. '+distracting+'.'))
        return raws
    evidence=rec(0);alternate=rec(1)
    unknown=new(x if near else '')
    literal=panel=='literal' or (train and r.random()<.25)
    # The grounding swap must flip alias resolution but never literal resolution.
    mentions=[a,b,a,other,unknown] if literal else [x,y,x,other,unknown]
    parties=[a,b,a if literal else b,other,None]
    packets=[evidence,evidence,alternate,evidence,evidence]
    gold=[];act=[]
    for packet,mention,person in zip(packets,mentions,parties):
        routed=mention if mention in stub else interpret(packet).get(mention)
        assert routed==person
        idx=stub.index(person) if person is not None else CAP
        value=old.copy()
        if idx<CAP:value[idx]=replacement
        gold.append(value);act.append(idx)
    return stub,old,packets,mentions,replacement,gold,act

def fixtures(n,seed,panel):
    r=random.Random(seed)
    out=[[] for _ in range(7)]
    for _ in range(n):
        names,old,packets,update,value,gold,act=world(r,panel)
        arrays=([pack(x) for x in names],old,[[encode(s) for s in p] for p in packets],
                [pack(x) for x in update],value,gold,act)
        for a,x in zip(out,arrays):a.append(x)
    return tuple(torch.from_numpy(np.asarray(a,dtype=np.uint8)) for a in out)

def flat(packet):
    n,o,p,u,v,y,a=packet
    r=lambda x:x[:,None].expand(-1,5,*x.shape[1:]).flatten(0,1)
    return r(n),r(o),p.flatten(0,1),u.flatten(0,1),r(v),y.flatten(0,1),a.flatten(0,1)

def write(old,value,choice):
    # No model ever sees the correct identity or resulting state when selecting.
    sel=torch.arange(CAP,device=old.device)[None]==choice[:,None]
    return torch.where(sel,value[:,None],old)

def literal_route(n,u):
    equals=(n==u[:,None]).all(-1)
    return torch.where(equals.any(-1),equals.float().argmax(-1),CAP)

class Router(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        self.letter=nn.Embedding(28,8,padding_idx=0)
        self.word=nn.Linear(W*8,24)
        self.context=nn.Sequential(nn.Conv1d(24,32,5,padding=2),nn.GELU(),nn.Conv1d(32,24,5,padding=2),nn.GELU())
        self.lab=nn.Linear(24,2)
        self.film=nn.Linear(24,24)
        self.query=nn.Linear(24,24)
        self.null=nn.Parameter(torch.tensor(1.))
    def encode(self,x):return self.word(self.letter(x.long()).flatten(-2)).tanh()
    def forward(self,n,p,u,variant='normal'):
        m=(p!=0).any(-1)
        h=self.encode(p)*m[...,None]
        c=self.context(h.flatten(0,1).transpose(1,2)).transpose(1,2).reshape(h.shape)
        wordscore=self.lab(c)
        alias_gate=wordscore[...,0].masked_fill(~m,-1e9).softmax(-1)
        owner_gate=wordscore[...,1].masked_fill(~m,-1e9).softmax(-1)
        pv=(p==u[:,None,None,:]).all(-1)&m
        pn=(p[:,:,:,None,:]==n[:,None,None,:,:]).all(-1)&m[...,None]
        if variant=='no_evidence':
            pv=torch.zeros_like(pv);pn=torch.zeros_like(pn); p=p*0
        literal=(n==u[:,None,:]).all(-1)
        if self.arm=='token':
            # A bounded within-record lexical join. Both token roles are learned.
            # Matching does not create a canonical alias table or assume positions.
            alias=(alias_gate*pv).sum(-1)
            owner=(owner_gate[...,None]*pn).sum(-2)
            logits=14*(alias[...,None]*owner).amax(dim=1)
        else:
            # Same context stack/gates, but compare pooled vectors rather than words.
            x=F.normalize(self.film((alias_gate[...,None]*h).sum(-2)),dim=-1)
            address=F.normalize(self.film((owner_gate[...,None]*h).sum(-2)),dim=-1)
            uq=F.normalize(self.query(self.encode(u)),dim=-1)
            named=F.normalize(self.query(self.encode(n)),dim=-1)
            a=((x*uq[:,None]).sum(-1)*3).sigmoid()
            b=(address[:,:,None]*named[:,None]).sum(-1)
            logits=7*(a[...,None]*b).amax(dim=1)
            if variant=='no_evidence':logits=logits*0
        logits=logits+14*literal
        return torch.cat([logits,self.null.expand(len(n),1)],-1)

def objective(logits,old,value,gold):
    # Marginalize all writes consistent with observed final state; no slot
    # labels in the optimization interface. In these fixtures the observation
    # usually identifies the correct action uniquely.
    actions=torch.arange(CAP+1,device=old.device)
    hypothetical=torch.where(torch.arange(CAP,device=old.device)[None]==actions[:,None],
                             value[:,None,None],old[:,None])
    ok=(hypothetical==gold[:,None]).all(-1)
    return -torch.logsumexp(logits.log_softmax(-1).masked_fill(~ok,-1e9),-1).mean()

@torch.inference_mode()
def evaluate(m,data):
    rows=[]
    for batch in zip(*(z.split(64) for z in data)):
        n,o,p,u,v,g,a=flat(batch)
        pick=m(n,p,u).argmax(-1)
        blind=m(n,p,u,'no_evidence').argmax(-1)
        l=literal_route(n,u)
        hard=(write(o,v,pick)==g).all(-1).reshape(-1,5)
        rows.append(torch.stack([hard,(pick==a).reshape(-1,5),
                (write(o,v,blind)==g).all(-1).reshape(-1,5),
                (write(o,v,l)==g).all(-1).reshape(-1,5)],1))
    d=torch.cat(rows)
    return dict(n=len(d),strict=d.all(-1).sum(0).tolist(),by_view=d.sum(0).tolist(),
        swap_pair=int(d[:,0,0].logical_and(d[:,0,2]).sum()))

@torch.inference_mode()
def bench(m,data):
    n,o,p,u,v,_,_=data; res={}
    for b in (1,32,128):
        args=(n[:b],p[:b,0].contiguous(),u[:b,0].contiguous())
        def f():return write(o[:b],v[:b],m(*args).argmax(-1))
        for _ in range(10):f()
        torch.cuda.synchronize();times=[]
        for _ in range(9):
            t=time.perf_counter()
            for __ in range(16):f()
            torch.cuda.synchronize();times.append((time.perf_counter()-t)*1000/16)
        res[b]={'median_ms':statistics.median(times),'samples_ms':times}
    return res

def audit():
    check=0
    for panel in PANELS:
        r=random.Random(931)
        for _ in range(512):
            n,o,p,u,v,g,a=world(r,panel)
            for x,y in zip(p[0],p[2]):
                assert sorted(re.findall('[a-z]+',x))==sorted(re.findall('[a-z]+',y))
            assert u[0]==u[2]
            if panel!='literal':assert a[0]!=a[2] and g[0]!=g[2]
            else:assert a[0]==a[2]
            assert a[4]==CAP and g[4]==o and len(set(n))==CAP
            check+=5
        data=fixtures(64,98,panel)
        n,o,p,u,v,g,a=flat(data)
        assert torch.equal(write(o,v,a),g)
        assert (n[:,:,0]>=20).all() and (n[:,:,0]<=23).all()
        l=literal_route(n,u).reshape(-1,5)
        assert (l[:,4]==CAP).all() and (l[:,3]!=CAP).all()
        assert torch.equal(l,a.reshape(-1,5)) if panel=='literal' else (l[:,:3]==CAP).all()
    matched=fixtures(16,39,'train')
    assert matched[0][:,:,0].max()<=19
    n,o,p,u,v,g,a=flat(matched)
    summary={}
    for arm in ARMS:
        m=Router(arm)
        z=m(n,p,u);objective(z,o,v,g).backward()
        assert all(x.grad is None or x.grad.isfinite().all() for x in m.parameters())
        # Serialize only bounded evidence tokens, prior names and values.
        snapshot=(n.clone(),p.clone(),o.clone())
        assert torch.equal(z,m(snapshot[0],snapshot[1],u))
        summary[arm]={'allocated':sum(t.numel() for t in m.parameters()),'active':sum(t.numel() for t in m.parameters() if t.grad is not None)}
    return dict(parser_verified_views=check,params=summary,active_bytes=CAP*(W+1)+P*T*W,
                literal_write_no_collision=True,unknown_is_no_write=True,restore_same_logits=True)

def run(log=print):
    if not torch.cuda.is_available():raise RuntimeError('CUDA required to fit')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    tests={a:tuple(t.cuda() for t in fixtures(N,83571,a)) for a in PANELS}
    rows=[]
    for i,seed in enumerate(SEEDS):
        dataset=tuple(z.cuda() for z in fixtures(STEPS*B,seed+1121,'train'))
        for arm in (ARMS if i%2==0 else ARMS[::-1]):
            torch.manual_seed(seed);m=Router(arm).cuda()
            opt=torch.optim.AdamW(m.parameters(),lr=.003)
            for j in range(0,len(dataset[0]),B):
                n,o,p,u,v,g,_=flat(tuple(x[j:j+B] for x in dataset))
                loss=objective(m(n,p,u),o,v,g)
                opt.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
            m.eval()
            row=dict(arm=arm,seed=seed,panels={a:evaluate(m,p) for a,p in tests.items()},timing=bench(m,tests['near']))
            rows.append(row);log(json.dumps(dict(arm=arm,seed=seed,completed=len(rows),near=row['panels']['near']['strict'][0])))
    return dict(protocol='COG-FIDELITY-002',rows=rows,steps=STEPS,batch=B,n=N,gpu=torch.cuda.get_device_name(),
                torch=str(torch.__version__),logical_carried_bytes=CAP*(W+1)+P*T*W)

if __name__=='__main__':
    torch.set_num_threads(1)
    print(json.dumps(audit(),indent=2))
