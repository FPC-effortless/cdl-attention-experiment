"""Frozen-weight, full-passage causal replay. Each event uses only bytes through the current digit."""
from pathlib import Path
import sys,re,json,itertools
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cog-clause-frame-034'))
from exp034 import base,SEEDS,torch,np,make_rows,s,change,third,ROOT,read,training
import reglayer033 as reg
import panels033
from functools import lru_cache

@lru_cache(maxsize=12000)
def events(raw):
    text=raw.decode('ascii'); first=np.zeros(len(text),bool);cue=first.copy();new=first.copy();digit=first.copy()
    seen=set();start=0
    for i,c in enumerate(text):
        first[i]=start==0
        if c in ' .:!?\n':
            clause=text[start:i+1].lstrip()
            cue[i]=bool(re.match(r'(?i)^(?:Rule:\s+|(?:Please\s+)?Trust\s+)[a-z]+[ .:!?\n]$',clause))
        if c in '0123' and i and text[i-1]==':':
            owner=re.search(r'([A-Za-z]+):$',text[start:i])
            if owner:
                name=owner[1];digit[i]=True;new[i]=name not in seen;seen.add(name)
        if c in '.!?\n':start=i+1
    return first,cue,new,digit

class Intervention:
    def __init__(self,seed):
        self.m=base(seed);self.l=self.m.m.parent.core.blocks[0]
        self.l.load_key.register_forward_hook(self.load)
        self.l.write.register_forward_hook(self.record)
    def record(self,mod,args,z):self.raw_gain=z.squeeze(-1)
    def load(self,mod,args,z):
        if self.lock=='none':return z
        allow=self.masks[0 if self.lock=='first' else 1]
        return z.masked_fill(~allow[...,None],-30)
    def update(self,k,v,q,g,b):
        if self.control=='native':return self.native(k,v,q,g,b)
        prior=self.raw_gain.sigmoid().square()
        new,dig=self.masks[2:]
        if self.control.startswith('key'):
            # Compare each candidate write key to earlier digit-write keys. No owner identity input.
            occupied=torch.zeros_like(dig)
            ix=dig[0].nonzero().flatten()
            # Prompts are grouped by length; digit positions can still vary across rows.
            for j in dig.any(0).nonzero().flatten().tolist():
                if j:
                    sims=(k[:,:j]*k[:,j:j+1]).sum(-1).masked_fill(~dig[:,:j],-2)
                    occupied[:,j]=sims.amax(1)>float(self.control[3:])
            new=dig&~occupied
        if self.control=='floor' or self.control.startswith('key'):val=torch.maximum(g,prior)
        elif self.control=='neutral':val=prior
        elif self.control=='fixed':val=torch.full_like(g,.77)
        else:raise ValueError(self.control)
        # Preserve the model's discrete role decision at every position.
        val=val*(g>0)
        return self.native(k,v,q,torch.where(new,val,g),b)
    def __call__(self,x):
        self.masks=torch.as_tensor(np.asarray([events(bytes(row)) for row in x.tolist()])).transpose(0,1)
        self.native=reg.delta;reg.delta=self.update
        try:return self.m(x)
        finally:reg.delta=self.native

def shift(text,p,style):
    if style=='intro':return 'Today. '+text
    if style=='second':
        correct=text.split()[1][:-1];return 'Rule: '+p[1-p.index(correct)]+'. '+text
    if style=='moved':
        a,b,c=text.split('. ',2);return b+'. '+a+'. '+c
    if style=='trust':return text.replace('Rule: ','Please trust ')
    return text

def jobs(records,marker,style):
    batches=defaultdict(list)
    for wi,(w,n,p) in enumerate(records):
        for src in (0,1):
            for j,(t,y) in enumerate(make_rows(w,n,p,src,'match','far')):
                rows=[(0,t)]
                if j%4>=2:
                    hits=list(re.finditer(r'Log: +[A-Za-z]+:[0-3]\. ',t));rows.append((1,t[:hits[j%4].end()]+t[t.index('What code for '):]))
                for im,raw in rows:
                    text=change(shift(raw,p,style),marker)
                    batches[len(text)].append((text,wi,src,j//4,j%4,im,y))
    for batch in batches.values():
        for i in range(0,len(batch),48):
            rows=batch[i:i+48]
            yield s.old.ids([r[0] for r in rows]),np.array([r[1:] for r in rows]).T

@torch.inference_mode()
def measure(m,data,count):
    hits=np.zeros((count,2,2,4,2),bool)
    for x,fields in data:
        w,sr,mode,owner,im,y=fields
        hits[w,sr,mode,owner,im]=(m(x)[:,-1].argmax(1).numpy()==y)
    f=hits[...,0]
    return np.stack((hits[...,1].sum((1,2,3)),f[...,0].all(2).sum(1),f.all((1,2,3))),1).tolist()

def store(f,x):(HERE/f).write_text(json.dumps(x,separators=(',',':')))
def arm(a):return '/'.join(a)
ARMS=list(itertools.product(('none','first','cue'),('native','floor','neutral','fixed','key0.65','key0.85','key0.95')))
MARKS=('Log','Desk','Local file','Daily memo','Memo','New fact','Note','Item')
def run(job):
    stage,seed=job;torch.set_num_threads(1);m=Intervention(seed)
    if stage=='screen':
        panels=[(a,'ordinary',read(HERE/'screen.json')) for a in MARKS[:4]];arms=ARMS
    else:
        records=read(HERE/'confirm.json')
        panels=[(a,'ordinary',records) for a in MARKS]+[('Local file',st,records[:16]) for st in ('intro','second','moved','trust')]+[('Log','FreshC',third())]
        arms=[tuple(k.split('/')) for k in read(HERE/'choices.json')]
    out={}
    for mk,st,ds in panels:
        data=list(jobs(ds,mk,st));out[mk+'|'+st]={}
        for a in arms:
            m.lock,m.control=a
            out[mk+'|'+st][arm(a)]=measure(m,data,len(ds))
        store(f'{stage}-{seed}.json',out)
def select():
    parts=[read(HERE/f'screen-{seed}.json') for seed in SEEDS]
    scores={}
    for lock,c in ARMS:
        k=arm((lock,c));sums=np.array([[p[t][k] for p in parts] for t in parts[0]]).sum((1,2))
        scores[k]=[int(sums[:,2].min()),int(sums[:,1].min()),int(sums[:,2].sum()),int(sums[:,1].sum())]
    best=max(scores,key=scores.get);address=max((k for k in scores if '/key' in k),key=scores.get)
    store('scores.json',scores);store('choices.json',list(dict.fromkeys(['none/native','first/native','cue/native','none/floor','cue/floor',best,address])))
if __name__=='__main__':
    extra=sum([read(ROOT/k) for k in ('worlds.json','panel2.json','panel3.json')],[])
    extra+=read(ROOT.parent/'cog-endpoint-distill-033'/'third-panel.json')+read(ROOT.parent/'cog-endpoint-distill-033'/'worlds.json')
    for seed in SEEDS:extra.extend((w,n,None) for w,n,*_ in training(seed+3400)[:352])
    # Prior evaluation supplies a known held-out name pool. World keys and source strings are new.
    names=sorted({n for f in ('worlds.json','panel2.json','panel3.json') for _,ns,_ in read(ROOT/f) for n in ns})
    banned={panels033.key(w) for w,_,_ in extra};used={z for _,_,p in extra if p for z in p}
    rng=np.random.default_rng(35035);rng.shuffle(names)
    for filename,size in [('screen.json',12),('confirm.json',48)]:
        records=[]
        while len(records)<size:
            ids=rng.permutation(4);v=rng.integers(4,size=4)
            if v[0]==v[1] or len(set(v))==4:continue
            w=(ids.tolist(),v.tolist(),int(rng.integers(2)),int(rng.choice([i for i in range(4) if i not in v[:2]])))
            if panels033.key(w) in banned:continue
            pair=panels033.words(rng,7,'first')
            if any(x in used for x in pair):continue
            banned.add(panels033.key(w));used.update(pair);records.append((w,[names.pop() for _ in range(4)],pair))
        store(filename,records)
    with ProcessPoolExecutor(3) as ex:
        list(ex.map(run,[('screen',s) for s in SEEDS]));select()
        list(ex.map(run,[('confirm',s) for s in SEEDS]))
