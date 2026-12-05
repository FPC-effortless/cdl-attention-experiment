"""Answer-only alias grounding in a fixed 15-unit relay. No route labels as input."""
import random,re
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from parent_relay import D,LEVELS,leaf

PANELS=('literal_control','alias_new_names','alias_reworded','alias_close_names')
QMAX, AMAX, W = 22, 7, 8
ORDER=[0,2,1,5,6,3,4,11,12,13,14,7,8,9,10]
TRAIN_DECL=('{} uses {}.','{} is called {}.')
TEST_DECL=('{} is a name for {}.','{} is what they call {}.')
TRAIN_QUERY=('Find {}.','Read {}.')
TEST_QUERY=('Find who uses {}.','Read who is called {}.')
AD=('I publish as {}.','My name is {}.')
LETTERS='abcdefghijklmnopqrstuvwxyz'

def fields(s): return re.findall(r'[a-z]+|[.]',s.lower())
def pack(s,n):
    tokens=fields(s)
    if len(tokens)>n or any(len(t)>W for t in tokens):raise ValueError((s,tokens))
    out=np.zeros((n,W),dtype=np.uint8)
    for i,t in enumerate(tokens):
        out[i,:len(t)]=np.frombuffer(t.encode(),np.uint8)-96 if t!='.' else [27]
    return out

def declaration(name,alias,variant,fresh):
    if fresh:return TEST_DECL[variant].format(alias,name)
    return TRAIN_DECL[variant].format(name,alias)

def text_for(pair,alias,requested,variants,order,fresh):
    return ' '.join([declaration(pair[j],alias[j],variants[j],fresh) for j in order]+[(TEST_QUERY if fresh else TRAIN_QUERY)[variants[2]].format(requested)])

def oracle(cue,ads,literal=False):
    lines=[x.strip().lower() for x in cue.split('.') if x.strip()]
    names=[]
    for raw in ads:
        matched=re.fullmatch(r'(?:i publish as|my name is) ([a-z]+)\.',raw.lower().strip())
        if not matched:raise ValueError(raw)
        names.append(matched[1])
    query=re.fullmatch(r'(?:find(?: who uses)?|read(?: who is called)?) ([a-z]+)',lines[-1])
    if not query:raise ValueError(cue)
    mention=query[1]
    if not literal and mention not in names:
        resolved={}
        for line in lines[:-1]:
            normal=re.fullmatch(r'([a-z]+) (?:uses|is called) ([a-z]+)',line)
            reverse=re.fullmatch(r'([a-z]+) is (?:a name for|what they call) ([a-z]+)',line)
            if normal:resolved[normal[2]]=normal[1]
            elif reverse:resolved[reverse[1]]=reverse[2]
            else:raise ValueError(line)
        mention=resolved.get(mention,'')
    return names.index(mention) if mention in names else -1

def walk(routes):
    i=0
    for _ in range(3):
        if routes[i]<0:return -1
        i=2*i+1+routes[i]
    return i

def world(r,panel):
    tr=panel=='train'
    fresh=panel in ('alias_reworded','alias_close_names')
    literal=panel=='literal_control' or (tr and r.random()<.25)
    close=panel=='alias_close_names' or (tr and r.random()<.25)
    initials='pqrs' if tr else 'tuvw'
    used=set()
    def token():
        while True:
            word=r.choice(initials)+''.join(r.choices(LETTERS,k=4))
            if word not in used:used.add(word);return word
    ad=['']*15;cue=['']*7;route=[];root_flip=None
    for i in range(7):
        a=token();b=token()
        if close:
            # Names share the first four characters, not an ID prefix for the model.
            b=a[:-1]+r.choice([c for c in LETTERS if a[-1]!=c and a[:-1]+c not in used] or [a[-1]])
            assert b!=a;used.add(b)
        names=[a,b]
        r.shuffle(names)
        tags=[token(),token()]
        side=r.randrange(2);route.append(side)
        order=[0,1];r.shuffle(order);styles=[r.randrange(2) for _ in range(3)]
        ask=names[side] if literal else tags[side]
        cue[i]=text_for(names,tags,ask,styles,order,fresh)
        if i==0:
            # Alias switch only moves the existing names across their declarations.
            # Literal switch changes the requested public name instead.
            root_flip=text_for(names if literal else names[::-1],tags,names[1-side] if literal else ask,styles,order,fresh)
        for j,n in enumerate(names):ad[2*i+1+j]=r.choice(AD).format(n)
    p=[0]*7+[r.randrange(2) for _ in range(8)]
    p[0]=r.randrange(2)
    alt=route.copy();alt[0]^=1
    i,j=walk(route),walk(alt);p[j]=p[i]^1
    p1=p.copy();p1[i]^=1
    p2=p.copy();p2[7+(i-7+1)%8]^=1
    t=cue.copy();t[0]=root_flip
    route_swap=[1-route[0],route[2],route[1],*route[5:7],*route[3:5]]
    return [(cue,ad,p,route),(cue,ad,p1,route),(cue,ad,p2,route),
            (t,ad,p,alt),([cue[i] for i in ORDER[:7]],[ad[i] for i in ORDER],[p[i] for i in ORDER],route_swap)],literal

def fixtures(n,seed,panel):
    if panel not in ('train',*PANELS):raise ValueError(panel)
    r=random.Random(seed);qs=[];ads=[];vs=[];ys=[];rs=[];lits=[]
    for _ in range(n):
        cases,_=world(r,panel)
        cu={}; adv={}
        qq=[];aa=[];vv=[];yy=[];rr=[];ll=[]
        for cue,ad,v,route in cases:
            # Each packet is just characters, token boundaries, and independent payload bits.
            for s in cue:
                if s not in cu:cu[s]=pack(s,QMAX)
            for s in ad:
                if s not in adv:adv[s]=pack(s,AMAX)
            q=np.stack([cu[s] for s in cue]);a=np.stack([adv[s] for s in ad])
            expected=[oracle(cue[i],ad[2*i+1:2*i+3]) for i in range(7)]
            assert expected==route
            lit=[oracle(cue[i],ad[2*i+1:2*i+3],True) for i in range(7)]
            li=walk(lit)
            qq.append(q);aa.append(a);vv.append(v);yy.append(v[walk(route)]^v[0]);rr.append(route);ll.append(v[li]^v[0] if li>=0 else -1)
        qs.append(qq);ads.append(aa);vs.append(vv);ys.append(yy);rs.append(rr);lits.append(ll)
    return tuple(torch.from_numpy(np.asarray(a,dtype=d)) for a,d in zip([qs,ads,vs,ys,rs,lits],[np.uint8,np.uint8,np.int8,np.int8,np.int8,np.int8]))

class TokenPhrase(nn.Module):
    def __init__(self):
        super().__init__()
        self.letters=nn.Embedding(28,6,padding_idx=0)
        self.word=nn.Linear(W*6,20)
        self.seq=nn.GRU(20,16,batch_first=True,bidirectional=True)
        self.norm=nn.LayerNorm(32)
    def forward(self,ids):
        shape=ids.shape
        tokens=ids.reshape(-1,*shape[-2:]).long()
        mask=(tokens!=0).any(-1)
        w=self.word(self.letters(tokens).flatten(-2)).tanh()*mask[...,None]
        state,_=self.seq(w)
        pooled=(state*mask[...,None]).sum(1)/mask.sum(-1,keepdim=True).clamp_min(1)
        return self.norm(pooled).reshape(*shape[:-2],32)

class AliasRelay(nn.Module):
    def __init__(self,arm):
        super().__init__()
        if arm not in ('tied8','untied8'):raise ValueError(arm)
        self.arm=arm
        self.phrase=TokenPhrase()
        self.q=nn.Linear(32,8,bias=False)
        if arm=='untied8':self.k=nn.Linear(32,8,bias=False)
        self.log_scale=nn.Parameter(torch.tensor(2.0794415))
        self.init=nn.Linear(1,D)
        self.msg=nn.ModuleList(nn.Linear(D,D) for _ in LEVELS)
        self.up=nn.ModuleList(nn.Linear(2*D,D) for _ in LEVELS)
        self.gate=nn.ModuleList(nn.Linear(D,D) for _ in LEVELS)
        self.out=nn.Sequential(nn.Linear(D,D),nn.Tanh(),nn.Linear(D,2))
    def headers(self,q,k):
        a=F.normalize(self.q(self.phrase(q)),dim=-1,eps=1e-6)
        b=F.normalize((self.q if self.arm=='tied8' else self.k)(self.phrase(k[:,1:])),dim=-1,eps=1e-6)
        return (a[:,:,None]*b.reshape(len(a),7,2,8)).sum(-1)*self.log_scale.clamp(0,4.).exp()
    def relay(self,v,logits,mode='dense',rounds=3,forced=None):
        s=self.init(v.float().mul(2).sub(1).unsqueeze(-1)).tanh()
        picks=logits.argmax(-1) if forced is None else forced.long()
        for i,(a,b) in enumerate(LEVELS[:rounds]):
            own=s[:,a:b]; child=s[:,2*a+1:2*b+1].reshape(-1,b-a,2,D)
            if mode=='dense':
                m=(self.msg[i](child).tanh()*logits[:,a:b].softmax(-1)[...,None]).sum(-2)
            elif mode=='none':m=torch.zeros_like(own)
            else:
                chosen=child.gather(2,picks[:,a:b,None,None].expand(-1,-1,1,D)).squeeze(2)
                m=self.msg[i](chosen).tanh()
            out=own+self.gate[i](own).sigmoid()*self.up[i](torch.cat([own,m],-1)).tanh()
            s=torch.cat([s[:,:a],out,s[:,b:]],1)
        return self.out(s[:,0]),picks
    def forward(self,q,k,v,mode='dense'):
        return self.relay(v,self.headers(q,k),mode)[0]
