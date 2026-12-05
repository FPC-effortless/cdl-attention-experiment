import argparse, collections, hashlib, json, math, os, random, re, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TYPES = ['PER','LOC','ORG','MISC','TIME','NUM']
CUTS = (.1,.15,.2,.25,.3,.35,.4,.45,.5,.55,.6,.65,.7,.75,.8,.85,.9,.95)
BUCKETS = 8192
ROOT = Path('upstream/dataset')

def norm(s):
    return s.casefold()

def read():
    data = [json.loads((ROOT/f're2docred_{part}_re.json').read_text()) for part in ('train','dev','test')]
    hashes = [set() for _ in data]
    for i,ds in enumerate(data):
        for d in ds:
            key=tuple(norm(w) for s in d['sents'] for w in s)
            hashes[i].add(key)
    clean = [[d for d in ds if i == 2 or tuple(norm(w) for s in d['sents'] for w in s) not in set.union(*hashes[i+1:])] for i,ds in enumerate(data)]
    return clean,[len(ds) for ds in data]

def tokens_id(tokens):
    def feat(w):
        def h(x):
            return 1+(int.from_bytes(hashlib.blake2s(x.encode(),digest_size=4).digest(),'little')%(BUCKETS-1))
        s=norm(w)
        return [h('w'+s),h('p'+s[:3]),h('s'+s[-3:]),h('c'+''.join('U' if c.isupper() else 'l' if c.islower() else 'd' if c.isdigit() else c for c in w)[:12])]
    return np.asarray([feat(w) for w in tokens],dtype=np.int64)

def groups(spans,toks):
    out={}
    for a,b in sorted(spans):
        key = tuple(map(norm,toks[a:b]))
        out.setdefault(key,[]).append((a,b))
    return list(out.values())

def doc(d,rel):
    offs=np.cumsum([0]+[len(s) for s in d['sents']])
    toks=[w for s in d['sents'] for w in s]
    tags=np.zeros(len(toks),dtype=np.int64)
    owners=collections.defaultdict(set)
    typed=[]
    by_sent=[]
    for l,mentions in enumerate(d['vertexSet']):
        by_sent.append({m['sent_id'] for m in mentions})
        for m in mentions:
            a,b=(int(offs[m['sent_id']])+p for p in m['pos'])
            if not 0<=a<b<=len(toks): continue
            owners[a,b].add(l)
            typ=m['type']
            if typ in TYPES:
                typed.append((a,b,TYPES.index(typ)))
    chosen=[]
    for a,b,t in sorted(typed,key=lambda x:(x[0]-x[1],*x)):
        if any(tags[a:b]): continue
        tags[a]=1+2*t
        tags[a+1:b]=2+2*t
        chosen.append((a,b))
    gs=groups(chosen,toks)
    exact={(p['h'],p['t'],rel[p['r']]) for p in d['labels']}
    cross={z for z in exact if not by_sent[z[0]]&by_sent[z[1]]}
    return dict(title=d['title'],toks=toks,ids=tokens_id(toks),tags=tags,groups=gs,owners=dict(owners),exact=exact,cross=cross)

def encode(docs):
    L=max(len(d['ids']) for d in docs)
    x=np.zeros((len(docs),L,4),np.int64)
    tags=np.full((len(docs),L),-100,np.int64)
    for i,d in enumerate(docs):
        n=len(d['ids']);x[i,:n]=d['ids'];tags[i,:n]=d['tags']
    return torch.from_numpy(x),torch.from_numpy(tags)

def predicted(tags,n):
    spans=[];i=0
    while i<n:
        t=int(tags[i])
        if t<=0 or t%2==0:
            i+=1;continue
        j=i+1
        while j<n and tags[j]==t+1: j+=1
        spans.append((i,j))
        i=j
    return spans

def owners(gs,d):
    out=[]
    for g in gs:
        cnt=collections.Counter(e for ab in g for e in d['owners'].get(ab,()))
        order=cnt.most_common()
        out.append(order[0][0] if order and (len(order)==1 or order[0][1]>order[1][1]) else None)
    return out

class Block(nn.Module):
    def __init__(self,kind,w):
        super().__init__()
        self.kind=kind
        self.a=nn.MultiheadAttention(w,4,batch_first=True) if kind=='attention' else nn.Conv1d(w,w,3,padding=1)
        self.n=nn.LayerNorm(w)
        self.m=nn.LayerNorm(w)
        self.ff=nn.Sequential(nn.Linear(w,2*w),nn.GELU(),nn.Linear(2*w,w))
    def forward(self,x,mask):
        t=self.n(x).masked_fill(~mask[:,:,None],0)
        if self.kind=='attention':
            y=self.a(t,t,t,key_padding_mask=~mask,need_weights=False)[0]
        else:
            y=self.a(t.transpose(1,2)).transpose(1,2)
        x=x+y
        return (x+self.ff(self.m(x))).masked_fill(~mask[:,:,None],0)

class Model(nn.Module):
    def __init__(self,kind,R,w=40):
        super().__init__()
        self.embedding=nn.Embedding(BUCKETS,w,padding_idx=0)
        self.blocks=nn.ModuleList([Block(kind,w),Block(kind,w)])
        self.ner=nn.Linear(w,1+2*len(TYPES))
        self.span=nn.Linear(2*w,w)
        self.left=nn.Linear(w,w);self.right=nn.Linear(w,w)
        self.h=nn.Linear(w,R);self.t=nn.Linear(w,R)
        self.out=nn.Linear(w,R)
        self.R=R
    def forward(self,x):
        mask=x[:,:,0]!=0
        a=self.embedding(x).mean(2)
        pos=torch.arange(x.shape[1],device=x.device)[:,None]
        inv=torch.exp(torch.arange(0,a.shape[-1],2,device=x.device)*(-math.log(10000)/a.shape[-1]))
        a=a+.1*torch.stack([(pos*inv).sin(),(pos*inv).cos()],dim=-1).flatten(1)
        for b in self.blocks: a=b(a,mask)
        return a,self.ner(a)
    def pairs(self,z,gs):
        if not gs: return z.new_zeros((0,0,self.R))
        # Use up to four exact-string repetitions, no gold cluster ID.
        # First/last token of each proposed mention; average repetitions.
        bounded=[g[:4] for g in gs]
        ab=torch.as_tensor([p for g in bounded for p in g],device=z.device)
        dst=torch.as_tensor([i for i,g in enumerate(bounded) for _ in g],device=z.device)
        h=self.span(torch.cat([z[ab[:,0]],z[ab[:,1]-1]],-1))
        h=h.new_zeros((len(gs),h.shape[-1])).index_add(0,dst,h)
        h=h/torch.as_tensor([len(g) for g in bounded],device=z.device)[:,None]
        l=self.left(h);r=self.right(h)
        return self.out(l[:,None]*r[None,:])+self.h(h)[:,None]+self.t(h)[None,:]

def train(model,data,opt,batch,rng,device):
    inds=sorted(range(len(data)),key=lambda i:len(data[i]['toks']))
    batches=[inds[i:i+batch] for i in range(0,len(inds),batch)]
    rng.shuffle(batches)
    model.train()
    for ids in batches:
        ds=[data[i] for i in ids]; x,y=encode(ds);x=x.to(device); y=y.to(device)
        z,tag=model(x)
        loss=F.cross_entropy(tag.flatten(0,1),y.flatten(),weight=tag.new_tensor([1.]+[2.]*(tag.shape[-1]-1)))
        pair=[]
        for i,d in enumerate(ds):
            gs=d['groups'];own=owners(gs,d)
            if len(gs)<2: continue
            zpair=model.pairs(z[i],gs)
            idx=collections.defaultdict(list)
            for k,a in enumerate(own):
                if a is not None: idx[a].append(k)
            target=torch.zeros_like(zpair)
            triples=[(a,b,r) for s,t,r in d['exact'] for a in idx[s] for b in idx[t] if a!=b]
            if triples:
                a,b,r=zip(*triples);target[a,b,r]=1
            keep=(~torch.eye(len(gs),dtype=torch.bool,device=device))
            # Upweight rare binary positives; same calibration grid for each arm.
            pair.append(F.binary_cross_entropy_with_logits(zpair[keep],target[keep],pos_weight=target.new_tensor(16.)))
        if pair: loss=loss+6*torch.stack(pair).mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),2.)
        opt.step()

def metrics(rows,cut):
    n=m=t=cr=ct=pr=0
    for d,p,s,cap,spans in rows:
        y={k for k,v in p.items() if v>=cut}
        t+=len(d['exact']); n+=len(y);m+=len(y&d['exact'])
        cr+=len(y&d['cross']);ct+=len(d['cross']);pr+=len(cap)
    return {'threshold':cut,'F1':2*m/max(n+t,1),'precision':m/max(1,n),'recall':m/max(1,t),
            'cross_recall':cr/max(1,ct),'cross_gold':ct,'proposal_recall_ceiling':pr/max(1,t),
            'predictions':n,'true_positives':m,'gold':t}

@torch.no_grad()
def evaluate(model,ds,device,cut=.1):
    model.eval();rows=[]
    for j in range(0,len(ds),16):
        batch=ds[j:j+16];x,_=encode(batch)
        z,tag=model(x.to(device));T=tag.argmax(-1).cpu().numpy()
        for i,d in enumerate(batch):
            spans=predicted(T[i],len(d['toks']))
            gs=groups(spans,d['toks']);own=owners(gs,d)
            ok={a for a in own if a is not None}
            ids=[a if a is not None else -1-k for k,a in enumerate(own)]
            s=model.pairs(z[i],gs).sigmoid().cpu().numpy()
            a,b,r=np.where(s>=cut)
            p={}
            for A,B,R in zip(a,b,r):
                if A==B: continue
                key=(ids[A],ids[B],int(R))
                p[key]=max(p.get(key,0.),float(s[A,B,R]))
            rows.append((d,p,ids,{k for k in d['exact'] if k[0] in ok and k[1] in ok},spans))
    return rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--kind',choices=['local','attention'],required=True)
    p.add_argument('--seed',type=int,default=107)
    p.add_argument('--epochs',type=int,default=4)
    p.add_argument('--batch',type=int,default=12)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--device',default='cpu')
    a=p.parse_args();torch.set_num_threads(a.threads);torch.manual_seed(a.seed)
    data,original=read()
    trainrels={r['r'] for d in data[0] for r in d['labels']}
    codes=sorted(trainrels)
    rel={c:i for i,c in enumerate(codes)}
    allrel=sorted({r['r'] for part in data for d in part for r in d['labels']}-trainrels)
    rel.update({c:len(rel) for c in allrel})
    data=[[doc(d,rel) for d in ds] for ds in data]
    device=torch.device(a.device); model=Model(a.kind,len(codes)).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    rng=random.Random(a.seed)
    base=Path(f'{a.kind}-{a.seed}')
    hist=[];best=-1
    for epoch in range(a.epochs):
        begin=time.monotonic()
        train(model,data[0],opt,a.batch,rng,device)
        rows=evaluate(model,data[1],device)
        m=max((metrics(rows,c) for c in CUTS),key=lambda m:m['F1'])
        hist.append(m);print(json.dumps(dict(epoch=epoch+1,seconds=time.monotonic()-begin,**m)),flush=True)
        if m['F1']>best:
            best=m['F1'];best_epoch=epoch+1;cut=m['threshold'];torch.save(model.state_dict(),str(base)+'.pt')
    model.load_state_dict(torch.load(str(base)+'.pt',map_location=device,weights_only=True))
    rows=evaluate(model,data[2],device,cut=cut)
    result=dict(kind=a.kind,seed=a.seed,torch=torch.__version__,device=a.device,
                params=sum(p.numel() for p in model.parameters()),original=original,used=list(map(len,data)),
                train_relation_types=len(codes),unseen_relation_types=allrel,best_epoch=best_epoch,dev=hist,test=metrics(rows,cut))
    print(json.dumps(result),flush=True)
    Path(str(base)+'.json').write_text(json.dumps(result,indent=2)+'\n')
    raw=[]
    for d,p,_,cap,spans in rows:
        raw.append(dict(title=d['title'],predictions=[[x,y,relcode(rel,r),score] for (x,y,r),score in sorted(p.items())],
                        gold=[[x,y,relcode(rel,r)] for x,y,r in sorted(d['exact'])],
                        cross=[[x,y,relcode(rel,r)] for x,y,r in sorted(d['cross'])],
                        gold_in_proposals=len(cap),predicted_spans=spans))
    Path(str(base)+'.predictions.json').write_text(json.dumps(raw,separators=(',',':'))+'\n')

def relcode(rel,r):
    return next(k for k,v in rel.items() if v==r)

if __name__=='__main__': main()
