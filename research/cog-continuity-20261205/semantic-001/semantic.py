"""Isolate directional updates under held-out combinations of language forms."""
import json,random,re,time,statistics
import torch
from torch import nn
from torch.nn import functional as F
P,A,L,D=8,8,18,32
SEEDS=(107,113,127)
ARMS=('local_joint','local_roles','recurrent_roles','attention_roles')
STEPS,B,N=360,24,384
TYPES=((('sold','gave'),('bought','received')),(('lent','loaned'),('borrowed','rented')))
BASE=dict(sold='sell',gave='give',bought='buy',received='receive',lent='lend',loaned='loan',borrowed='borrow',rented='rent')
WORDS=['<pad>','<key>','<unknown>','the','to','from','for','it','ownership','of','did','not',',','.']+sorted(set(BASE)|set(BASE.values()))
TOK={w:i for i,w in enumerate(WORDS)}
CELLS=[(i,f,s) for i in range(2) for f in range(2) for s in range(2)]
HOLD=(1,1,1)
VIEWS=5

def surface(a,b,obj,op,cell,neg=False):
    inv,front,syn=cell
    verb=TYPES[op][inv][syn]
    # Negation uses the same key identity and syntactic frame.
    sep='from' if inv else 'to'
    x,y=(b,a) if inv else (a,b)
    act=('did not '+BASE[verb]) if neg else verb
    if verb=='received':act+=' ownership of'
    return f'for the {obj}, {x} {act} it {sep} {y}.' if front else f'{x} {act} the {obj} {sep} {y}.'

def parse(text, people, objects):
    words=re.findall('[a-z]+|[,.]',text)
    if 'not' in words:return (A,0,0)
    verb={w:(i,j) for i,op in enumerate(TYPES) for j,group in enumerate(op) for w in group}
    order=[people.index(w) for w in words if w in people]
    thing=[objects.index(w) for w in words if w in objects]
    found=[verb[w] for w in words if w in verb]
    if len(order)!=2 or len(thing)!=1 or len(found)!=1:return (A,0,0)
    op,inv=found[0]
    return thing[0],op,order[0 if inv else 1]

def world(r,cells,fixture_kind,train):
    used=set(TOK)
    def nonce(stem):
        while True:
            z=stem+''.join(r.choices('abcdefghijklmnopqrstuvwxyz',k=4))
            if z not in used:used.add(z);return z
    people=[nonce('p' if train else 'u') for _ in range(P)]
    objs=[nonce('q' if train else 'v') for _ in range(A)]
    a,b=r.sample(range(P),2);o=r.randrange(A);op=r.randrange(2)
    rest=[i for i in range(P) if i not in (a,b)]
    original=[[r.choice(rest),r.choice(rest)] for _ in objs]
    who,some,item=people[a],people[b],objs[o]
    c,d=cells
    novel=nonce('u' if not train else 'p')
    packets=(surface(who,some,item,op,c),surface(who,some,item,op,d),
             surface(some,who,item,op,c),surface(who,some,item,op^1,c),
             surface(who,novel,item,op,c) if fixture_kind=='unknown' else surface(who,some,item,op,c,True))
    actions=[(o,op,b),(o,op,b),(o,op,a),(o,op^1,b),(A,0,0)]
    assert [parse(p,people,objs) for p in packets]==actions
    return people,objs,original,packets,actions

def fixtures(n,seed,name,train=False):
    rng=random.Random(seed);lang=random.Random(seed+113); data=[[] for _ in range(5)]
    menu=[c for c in CELLS if c!=HOLD] if train else CELLS
    panel={'familiar':((0,0,0),(1,0,0)),'lexical':((0,0,1),(1,0,1)),
           'fronted':((0,1,0),(1,1,0)),'held_combo':((0,0,0),HOLD)}
    for j in range(n):
        cells=tuple(lang.choices(menu,k=2)) if train else panel[name]
        people,objs,old,packets,expected=world(rng,cells,'unknown' if j%2 else 'neg',train)
        assert sorted(re.findall('[a-z]+',packets[0]))==sorted(re.findall('[a-z]+',packets[2]))
        ts=[];es=[];os=[];ys=[]
        for t,act in zip(packets,expected):
            words=re.findall('[a-z]+|[,.]',t)
            pad=L-len(words);assert pad>=0
            tokens=[TOK.get(w,1 if w in people or w in objs else 2) for w in words]+[0]*pad
            ep=[people.index(w) if w in people else P for w in words]+[P]*pad
            ap=[objs.index(w) if w in objs else A for w in words]+[A]*pad
            new=[list(x) for x in old]
            if act[0]<A:new[act[0]][act[1]]=act[2]
            ts.append(tokens);es.append(ep);os.append(ap);ys.append(new)
        for dst,arr in zip(data,(ts,es,os,old,ys)):dst.append(arr)
    return tuple(torch.tensor(x,dtype=torch.uint8) for x in data)

def flat(data):
    t,e,o,m,y=data
    return t.flatten(0,1),e.flatten(0,1),o.flatten(0,1),m[:,None].expand(-1,VIEWS,-1,-1).flatten(0,1),y.flatten(0,1)

class Semantic(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm;self.tokens=nn.Embedding(len(WORDS),D,padding_idx=0)
        self.position=nn.Parameter(torch.randn(L,D)*.035)
        self.types=nn.Embedding(3,D)
        if arm=='recurrent_roles':
            self.seq=nn.GRU(D,D,batch_first=True)
        elif arm=='attention_roles':
            self.seq=nn.MultiheadAttention(D,4,batch_first=True)
            self.post=nn.Sequential(nn.Linear(D,D),nn.GELU(),nn.Linear(D,D))
        else:self.seq=nn.Sequential(nn.Conv1d(D,D,3,padding=1),nn.GELU(),nn.Conv1d(D,D,3,padding=1))
        self.norm=nn.LayerNorm(D)
        self.dest=nn.Linear(D,1)
        self.item=nn.Linear(D,1)
        self.op=nn.Linear(D,3)
        if arm=='local_joint':self.join=nn.Linear(D,2)
    def forward(self,t,e,o):
        t,e,o=t.long(),e.long(),o.long()
        mask=t!=0
        ty=torch.where(e<P,1,torch.where(o<A,2,0))
        x=(self.tokens(t)+self.position+self.types(ty))*mask[...,None]
        if self.arm=='recurrent_roles':h=self.seq(x)[0]
        elif self.arm=='attention_roles':
            h=self.seq(x,x,x,key_padding_mask=~mask,need_weights=False)[0]
            h=h+self.post(h)
        else:h=self.seq(x.transpose(1,2)).transpose(1,2)
        h=self.norm(x+h)
        op=self.op((h*mask[...,None]).sum(1)/mask.sum(1,keepdim=True))
        dest=self.dest(h).squeeze(-1);item=self.item(h).squeeze(-1)
        p=e[...,None]==torch.arange(P,device=t.device)
        q=o[...,None]==torch.arange(A,device=t.device)
        if self.arm=='local_joint':
            people=(self.join(h)[:,:,None,:]+dest[:,:,None,None]).masked_fill(~p[...,None],-1e4).amax(1)
            scores=people[:,None].transpose(-1,-2)
        else:scores=dest[...,None].masked_fill(~p,-1e4).amax(1)[:,None,None]
        addr=item[...,None].masked_fill(~q,-1e4).amax(1)
        score=addr[:,:,None,None]+op[:,None,:2,None]+scores
        # Invalid entity/object spellings have no literal candidate via masks;
        # rejecting a sentence with an unknown participant is still learned.
        return torch.cat([score.flatten(1),op[:,2,None]],1)

def possible(old):
    # 8 objects x 2 fields x 8 destination persons, plus no-op.
    dev=old.device
    factors=torch.cartesian_prod(torch.arange(A,device=dev),torch.arange(2,device=dev),torch.arange(P,device=dev))
    obj,field,person=factors.t(); keys=torch.arange(A,device=dev)
    update=(keys[None,:,None]==obj[:,None,None])&(torch.arange(2,device=dev)[None,None,:]==field[:,None,None])
    table=torch.where(update[None],person.to(old.dtype)[None,:,None,None],old[:,None])
    return torch.cat([table,old[:,None]],1)

def choose(logits,old):
    # Single exact-address assignment; no replay or latent state change.
    pick=logits.argmax(-1); obj=pick//(2*P);field=(pick//P)%2;dest=pick%P
    k=torch.arange(A,device=old.device)[None,:,None]; j=torch.arange(2,device=old.device)[None,None,:]
    return torch.where((k==obj[:,None,None])&(j==field[:,None,None]),dest[:,None,None].to(old.dtype),old)

def loss(logits,old,new):
    ok=(possible(old)==new[:,None]).all(dim=(-1,-2))
    return -torch.logsumexp(logits.log_softmax(-1).masked_fill(~ok,-1e9),-1).mean()

def audit():
    names={}
    for panel in ('familiar','lexical','fronted','held_combo'):
        b=fixtures(512,891,panel);t,e,o,m,y=flat(b)
        assert (b[-1][:,0]==b[-1][:,1]).all()
        assert (~(b[-1][:,0]==b[-1][:,2]).all(dim=(-1,-2))).all()
        assert torch.equal(b[-1][:,-1],b[-2])
        vis=(possible(m)==y[:,None]).all(dim=(-1,-2))
        assert vis.any(-1).all()
        assert torch.equal(choose(vis.float(),m),y)
    p=fixtures(8,87,'test',True);t,e,o,m,y=flat(p)
    for arm in ARMS:
        model=Semantic(arm);z=model(t,e,o)
        assert z.shape==(len(t),A*2*P+1)
        loss(z,m,y).backward()
        assert all(w.grad is None or w.grad.isfinite().all() for w in model.parameters())
        names[arm]=sum(w.numel() for w in model.parameters())
    return dict(ground_truth_views=4*512*VIEWS,params=names,literal_writer_byte_state=A*2,held_training_frame=HOLD)

@torch.inference_mode()
def evaluate(net,data):
    answer=[];other=[]
    for b in zip(*(q.split(64) for q in data)):
        t,e,o,m,y=flat(b)
        got=choose(net(t,e,o),m)
        answer.append((got==y).all(dim=(-1,-2)).reshape(-1,VIEWS))
        other.append(((m!=y)|(m==got)).all(dim=(-1,-2)).reshape(-1,VIEWS))
    a=torch.cat(answer);j=torch.cat(other)
    return dict(strict=int(a.all(1).sum()),n=len(a),views=a.sum(0).tolist(),
                equivalent_pair=int(a[:,:2].all(1).sum()),reversal_pair=int(a[:,[0,2]].all(1).sum()),
                noncollateral=j.sum(0).tolist(),unknown_and_negative_separately=[int(a[1::2,4].sum()),int(a[::2,4].sum())])

@torch.inference_mode()
def timing(m,d):
    out={}
    for b in (1,32,128):
        t,e,o,s,_=d
        x=tuple(a[:b,0].contiguous() for a in (t,e,o));old=s[:b]
        def f():return choose(m(*x),old)
        for _ in range(8):f()
        torch.cuda.synchronize();a=[]
        for _ in range(9):
            start=time.perf_counter()
            for __ in range(16):f()
            torch.cuda.synchronize();a.append((time.perf_counter()-start)*62.5)
        out[b]=dict(median_ms=statistics.median(a),samples_ms=a)
    return out

def run(log=print):
    if not torch.cuda.is_available():raise RuntimeError('CUDA required for fitting')
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    panels={k:tuple(y.cuda() for y in fixtures(N,58173,k)) for k in ('familiar','lexical','fronted','held_combo')}
    rows=[]
    for i,seed in enumerate(SEEDS):
        tr=tuple(q.cuda() for q in fixtures(STEPS*B,seed+699,'train',True))
        for arm in ARMS[i:]+ARMS[:i]:
            torch.manual_seed(seed);m=Semantic(arm).cuda();opt=torch.optim.AdamW(m.parameters(),lr=.003)
            for b in zip(*(q.split(B) for q in tr)):
                t,e,o,s,y=flat(b);l=loss(m(t,e,o),s,y)
                opt.zero_grad(set_to_none=True);l.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
            m.eval()
            row=dict(arm=arm,seed=seed,panels={k:evaluate(m,p) for k,p in panels.items()},timing=timing(m,panels['held_combo']))
            rows.append(row);log(json.dumps(dict(arm=arm,seed=seed,completed=len(rows),strict=row['panels']['held_combo']['strict'])))
    return dict(protocol='COG-SEMANTIC-001',rows=rows,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__))
if __name__=='__main__':
    torch.set_num_threads(1);print(json.dumps(audit(),indent=2))
