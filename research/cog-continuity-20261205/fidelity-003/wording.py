"""Ground alias edits under factorial wording changes; veto inconsistent support."""
import json,random,re,statistics,time
import numpy as np
import torch
from torch.nn import functional as F
from parent import Router, pack, encode, write, objective, CAP, W, P, T, DECOY
ARMS=('narrow','diverse')
CELLS=('forward_known','forward_listed','reverse_known','reverse_listed','novel_lexeme')
SEEDS=(107,113,127)
STEPS,B,N=480,24,384
VIEWS=9
ROLES=('alias_a','alias_b','grounding_swap','literal_other','unknown','equal_source_conflict',
       'reordered_conflict','two_agree','reordered_agreement')
# Same relationship, two lexical predicates, two orientations. Neutral
# evidence: neither packet has priority; word order across records is irrelevant.
FORWARD='{} is {} as {}'
REVERSE='{} is what {} is {} as'
VERBS={'known':'known','listed':'listed','lexeme':'styled'}

def statement(canonical,alias,cell):
    order,verb=cell.split('_')
    if order=='novel':order='reverse'
    if order=='forward':return FORWARD.format(canonical,VERBS[verb],alias)
    return REVERSE.format(alias,canonical,VERBS[verb])

def raw_oracle(packet,recipients,mention):
    if mention in recipients:return recipients.index(mention)
    definite=set()
    for s in packet:
        for clause in s.split('.'):
            line=clause.strip()
            a=re.fullmatch(r'([a-z]+) is (?:known|listed|styled) as ([a-z]+)',line)
            b=re.fullmatch(r'([a-z]+) is what ([a-z]+) is (?:known|listed|styled) as',line)
            if a and a[2]==mention:definite.add(a[1])
            if b and b[1]==mention:definite.add(b[2])
    if len(definite)!=1:return CAP
    return recipients.index(next(iter(definite)))

def make_world(r,cell,training):
    alphabet='pqrs' if training else 'tuvw'
    used=set()
    def nonce(near=None):
        while True:
            name=(near[:-1] if near else r.choice(alphabet)+''.join(r.choices('abcdefghijklmnopqrstuvwxyz',k=3)))+r.choice('abcdefghijklmnopqrstuvwxyz')
            if name not in used:
                used.add(name);return name
    a=nonce();b=nonce(a);x=nonce();y=nonce(x);other=nonce()
    names=[a,b,other]+[nonce() for _ in range(CAP-3)]
    r.shuffle(names)
    new=r.randrange(8);old=[(new+r.randrange(1,8))%8 for _ in names]
    order=[0,1];r.shuffle(order)
    where=[r.randrange(2),r.randrange(2)];decoy_style=[r.randrange(2),r.randrange(2)]
    def packets(owners,aliases):
        p=[]
        for j in order:
            canonical=owners[j]
            tgt=statement(canonical,aliases[j],cell)
            side=DECOY[decoy_style[j]].format(b if canonical==a else a)
            p.append(side+'. '+tgt+'.' if where[j] else tgt+'. '+side+'.')
        return p
    base=packets([a,b],[x,y]);swap=packets([b,a],[x,y])
    conflict=packets([a,b],[x,x]);agreement=packets([a,a],[x,x])
    observations=[base,base,swap,base,base,conflict,conflict[::-1],agreement,agreement[::-1]]
    mentions=[x,y,x,other,nonce(x),x,x,x,x]
    owners=[a,b,b,other,None,None,None,a,a]
    expected=[names.index(n) if n else CAP for n in owners]
    assert [raw_oracle(p,names,u) for p,u in zip(observations,mentions)]==expected
    return names,old,observations,mentions,new,expected

def fixtures(n,seed,cell=None,arm=None):
    assert (cell is None)!=(arm is None)
    r=random.Random(seed);rng=random.Random(seed+307);out=[[] for _ in range(7)]
    for i in range(n):
        # Distinct RNG streams keep all names, layouts and payloads matched.
        used_cell=(rng.choice(CELLS[:3]) if arm=='diverse' else CELLS[0]) if arm else cell
        names,old,packets,mentions,v,expect=make_world(r,used_cell,arm is not None)
        num=5 if arm else VIEWS # no conflict/agreement cases in training
        y=[]
        for target in expect[:num]:
            nxt=old.copy()
            if target!=CAP:nxt[target]=v
            y.append(nxt)
        arrays=[list(map(pack,names)),old,[[encode(t) for t in p] for p in packets[:num]],
                [pack(x) for x in mentions[:num]],v,y,expect[:num]]
        for d,s in zip(out,arrays):d.append(s)
    return tuple(torch.from_numpy(np.asarray(s,dtype=np.uint8)) for s in out)

def flat(packet):
    n,o,p,u,v,y,d=packet
    vws=p.shape[1]
    r=lambda x:x[:,None].expand(-1,vws,*x.shape[1:]).flatten(0,1)
    return r(n),r(o),p.flatten(0,1),u.flatten(0,1),r(v),y.flatten(0,1),d.flatten(0,1)

class Model(Router):
    def __init__(self):
        super().__init__('token')
    def evidence(self,n,p,u):
        m=(p!=0).any(-1)
        h=self.encode(p)*m[...,None]
        c=self.context(h.flatten(0,1).transpose(1,2)).transpose(1,2).reshape(h.shape)
        wordscore=self.lab(c).masked_fill(~m[...,None],-1e9).softmax(-2)
        pv=(p==u[:,None,None,:]).all(-1)&m
        pn=(p[:,:,:,None,:]==n[:,None,None,:,:]).all(-1)&m[...,None]
        alias=(wordscore[...,0]*pv).sum(-1)
        owner=(wordscore[...,1,None]*pn).sum(-2)
        vote=14*(alias[...,None]*owner)
        literal=(n==u[:,None,:]).all(-1)
        logits=14*literal+vote.amax(1)
        return torch.cat([logits,self.null.expand(len(n),1)],-1),vote,pv.any(-1),literal
    def forward(self,n,p,u):
        return self.evidence(n,p,u)[0]

def veto(tops,valid):
    # Every relevant packet must have a unique local winner and agree with
    # every other relevant packet. No vote threshold was fit to heldout data.
    value,slots=tops.values,tops.indices
    tie=(value[...,0]==value[...,1])&valid
    conflicts=(slots[:,0,0]!=slots[:,1,0])&valid.all(-1)
    return (~valid.any(-1))|tie.any(-1)|conflicts

def actions(net,n,p,u):
    logits,ev,valid,literal=net.evidence(n,p,u)
    base=logits.argmax(-1)
    deny=veto(ev.topk(2,dim=-1),valid)&~literal.any(-1)
    guarded=torch.where(deny,CAP,base)
    return base,guarded

@torch.inference_mode()
def measure(net,data):
    rows=[]
    for z in zip(*(a.split(64) for a in data)):
        n,o,p,u,v,y,d=flat(z)
        base,guard=actions(net,n,p,u)
        for which in (base,guard):
            assert bool(((which==d)==(write(o,v,which)==y).all(-1)).all())
        rows.append(torch.stack([base==d,guard==d],-1).reshape(len(z[0]),VIEWS,2))
    t=torch.cat(rows)
    strict_disamb=t[:,:5].all(1).sum(0)
    complete=t.all(1).sum(0)
    return dict(n=len(t),five_view_strict=strict_disamb.tolist(),nine_view_strict=complete.tolist(),
                per_view_correct=t.sum(0).T.tolist(),conflict_pair_refusals=t[:,5:7].all(1).sum(0).tolist(),
                consensus_pair_commits=t[:,7:9].all(1).sum(0).tolist())

@torch.inference_mode()
def bench(m,data):
    n,o,p,u,v,_,_=data;out={}
    for bs in (1,32,128):
        nm=n[:bs];pm=p[:bs,0].contiguous();um=u[:bs,0].contiguous()
        def direct():return write(o[:bs],v[:bs],m(nm,pm,um).argmax(-1))
        def guard():return write(o[:bs],v[:bs],actions(m,nm,pm,um)[1])
        out[bs]={}
        for name,f in [('direct',direct),('guard',guard)]:
            for _ in range(10):f()
            torch.cuda.synchronize();times=[]
            for _ in range(9):
                st=time.perf_counter()
                for __ in range(15):f()
                torch.cuda.synchronize();times.append((time.perf_counter()-st)*1000/15)
            out[bs][name]=dict(median_ms=statistics.median(times),samples_ms=times)
    return out

def audit():
    total=0
    ref=fixtures(512,913,cell=CELLS[0])
    for cell in CELLS:
        z=fixtures(512,913,cell=cell)
        n,o,p,u,v,y,d=flat(z)
        assert torch.equal(write(o,v,d),y)
        assert (z[6][:,5:7]==CAP).all() and (z[6][:,7:9]!=CAP).all()
        assert torch.equal(z[2][:,5],z[2][:,6].flip(1))
        assert torch.equal(z[2][:,7],z[2][:,8].flip(1))
        assert torch.equal(z[6][:,0],z[6][:,7])
        assert (z[6][:,0]!=z[6][:,2]).all()
        assert torch.equal(z[3][:,0],z[3][:,2])
        for i in (0,1,3,4,5,6):
            assert torch.equal(z[i],ref[i])
        total+=len(n)
    # Finite policy audit for every pair of two confident singleton votes
    # over the 16 slots and all evidence-presence masks.
    vals=torch.eye(16)
    pairs=torch.cartesian_prod(torch.arange(16),torch.arange(16))
    votes=vals[pairs]
    for left in (False,True):
        for right in (False,True):
            valid=torch.tensor([left,right])[None].expand(len(pairs),-1)
            expected=(pairs[:,0]!=pairs[:,1]) if left and right else torch.full((len(pairs),),not(left or right))
            assert torch.equal(veto(votes.topk(2,dim=-1),valid),expected)
    tied=torch.ones((4,2,16))
    assert veto(tied.topk(2,dim=-1),torch.ones((4,2),dtype=torch.bool)).all()
    m=Model()
    z=fixtures(16,132,arm='diverse');n,o,p,u,v,y,d=flat(z)
    logits,votes,valid,literal=m.evidence(n,p,u)
    parent=Router('token');parent.load_state_dict(m.state_dict())
    assert torch.allclose(logits,parent(n,p,u),atol=1e-6,rtol=1e-6)
    objective(logits,o,v,y).backward()
    assert all(p.grad is None or p.grad.isfinite().all() for p in m.parameters())
    return dict(oracle_checked_views=total,policy_checks=4*len(pairs),paired_wording_heldout=True,
                unchanged_base_router=True,logical_retained_bytes=CAP*(W+1)+P*T*W,
                allocated_params=sum(p.numel() for p in m.parameters()),
                active_params=sum(p.numel() for p in m.parameters() if p.grad is not None))

def run(log=print):
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    tests={c:tuple(a.cuda() for a in fixtures(N,59031,cell=c)) for c in CELLS}
    rows=[]
    for i,seed in enumerate(SEEDS):
        for arm in (ARMS if i%2==0 else ARMS[::-1]):
            train=tuple(a.cuda() for a in fixtures(STEPS*B,seed+1091,arm=arm))
            torch.manual_seed(seed);m=Model().cuda()
            opt=torch.optim.AdamW(m.parameters(),lr=.003)
            for z in zip(*(x.split(B) for x in train)):
                n,o,p,u,v,y,_=flat(z)
                loss=objective(m(n,p,u),o,v,y)
                opt.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
            m.eval()
            row=dict(seed=seed,arm=arm,panels={c:measure(m,t) for c,t in tests.items()},
                     timing=bench(m,tests['reverse_listed']))
            rows.append(row)
            log(json.dumps(dict(seed=seed,arm=arm,completed=len(rows),
                                composition=row['panels']['reverse_listed']['nine_view_strict'])))
    return dict(protocol='COG-FIDELITY-003',rows=rows,n=N,steps=STEPS,batch=B,views=ROLES,
                gpu=torch.cuda.get_device_name(),torch=str(torch.__version__))

if __name__=='__main__':
    torch.set_num_threads(1)
    print(json.dumps(audit(),indent=2))
