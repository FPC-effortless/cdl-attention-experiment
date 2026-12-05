"""Practical frozen MiniLM reference for the exact COG-DWIE evaluator."""
import argparse, collections, json, random, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

THIS=Path(__file__).resolve().parent
DWIE=THIS.parent/'cog-real-relations-002/dwie-benchmark/cog-real-relations'
sys.path.insert(0,str(DWIE))
import train as base
base.ROOT=DWIE/'upstream/dataset'

PIN='1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
EPOCHS=8
SEEDS=(107,113,127)
WINDOW=256
STRIDE=64

class Encoder:
    def __init__(self):
        self.tok=AutoTokenizer.from_pretrained(str(THIS/'weights'),use_fast=True,local_files_only=True,trust_remote_code=False)
        self.model=AutoModel.from_pretrained(str(THIS/'weights'),local_files_only=True,trust_remote_code=False,use_safetensors=True).eval()
        self.dim=self.model.config.hidden_size
    @torch.inference_mode()
    def __call__(self,words):
        x=self.tok(words,is_split_into_words=True,return_overflowing_tokens=True,padding=True,
                   truncation=True,max_length=WINDOW,stride=STRIDE,return_tensors='pt')
        hidden=self.model(**{k:x[k] for k in ('input_ids','attention_mask','token_type_ids') if k in x}).last_hidden_state
        # A complete document may occupy several overlapping windows. For
        # every word, take the first wordpiece from its most central window.
        proposed={}
        for j in range(hidden.shape[0]):
            ids=x.word_ids(j)
            valid=[i for i,k in enumerate(ids) if k is not None]
            if not valid:continue
            seen=set()
            for i in valid:
                k=ids[i]
                if k in seen: continue
                seen.add(k)
                rank=min(i-valid[0],valid[-1]-i)
                if k not in proposed or rank>proposed[k][0]:
                    proposed[k]=(rank,j,i)
        out=hidden.new_zeros((len(words),self.dim))
        a=sorted(proposed)
        if a:
            js,is_=zip(*[(proposed[k][1],proposed[k][2]) for k in a])
            out[a]=hidden[js,is_,:]
        return out,len(words)-len(a)

class Heads(base.Model):
    def __init__(self,nrel,dim,fit):
        super().__init__('local',nrel,40)
        del self.embedding
        del self.blocks
        self.projection=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,40),nn.GELU(),nn.LayerNorm(40))
        self.fit=fit
    def forward(self,x):
        y=self.projection(x)
        return y,self.ner(y)

def encode_cached(docs):
    B=len(docs);L=max(len(d['toks']) for d in docs);H=docs[0]['feat'].shape[1]
    x=torch.zeros(B,L,H)
    y=torch.full((B,L),-100,dtype=torch.long)
    for i,d in enumerate(docs):
        n=len(d['toks']);x[i,:n]=d['feat'];y[i,:n]=torch.from_numpy(d['tags'])
    return x,y

def prepare():
    raw,orig=base.read()
    codes=sorted({r['r'] for d in raw[0] for r in d['labels']})
    unseen=sorted({r['r'] for ds in raw for d in ds for r in d['labels']}-set(codes))
    rel={c:i for i,c in enumerate(codes+unseen)}
    ds=[[base.doc(d,rel) for d in part] for part in raw]
    return ds,codes,unseen,orig

def features(docs,encoder):
    counts=[]
    for label,ds in zip(('train','dev','test'),docs):
        st=time.monotonic();miss=tot=0
        for i,d in enumerate(ds,1):
            z,m=encoder(d['toks'])
            d['feat']=z.half()
            miss+=m;tot+=len(d['toks'])
            if i%100==0:print('encoded',label,i,'/',len(ds),flush=True)
        counts.append(dict(split=label,documents=len(ds),tokens=tot,missing_wordpiece=miss,seconds=time.monotonic()-st))
        print('encoded',counts[-1],flush=True)
    return counts

def compact(rows):
    out=[]
    for d,p,_,cap,spans in rows:
        out.append(dict(title=d['title'],predictions=[[a,b,r,float(x)] for (a,b,r),x in sorted(p.items())],
                        gold=sorted(d['exact']),cross=sorted(d['cross']),gold_in_proposals=len(cap),predicted_spans=spans))
    return out

def main():
    arg=argparse.ArgumentParser();arg.add_argument('--threads',type=int,default=3);arg.add_argument('--epochs',type=int,default=EPOCHS)
    x=arg.parse_args();torch.set_num_threads(x.threads)
    ds,codes,unseen,orig=prepare()
    assert orig==[614,88,100] and [len(x) for x in ds]==orig
    enc=Encoder()
    custody=features(ds,enc)
    base.encode=encode_cached
    device=torch.device('cpu')
    result={'pin':PIN,'word_window':WINDOW,'wordpiece_overlap':STRIDE,'dataset_custody':custody,
            'n_pretrained':sum(p.numel() for p in enc.model.parameters()),'relation_codes':codes,'unseen':unseen,
            'torch':torch.__version__,'threads':torch.get_num_threads(),'epochs':x.epochs,'fits':{}}
    for seed in SEEDS:
        torch.manual_seed(seed);rng=random.Random(seed)
        head=Heads(len(codes),enc.dim,seed)
        opt=torch.optim.AdamW(head.parameters(),lr=.003)
        history=[];best=-1
        for e in range(x.epochs):
            st=time.monotonic()
            base.train(head,ds[0],opt,12,rng,device)
            dv=base.evaluate(head,ds[1],device)
            score=max((base.metrics(dv,i) for i in base.CUTS),key=lambda m:m['F1'])
            history.append(dict(epoch=e+1,seconds=time.monotonic()-st,**score))
            print('dev',seed,history[-1],flush=True)
            if score['F1']>best:
                best=score['F1'];cut=score['threshold'];ep=e+1
                torch.save(head.state_dict(),f'head-{seed}.pt')
        head.load_state_dict(torch.load(f'head-{seed}.pt',weights_only=True,map_location='cpu'))
        tst=base.evaluate(head,ds[2],device,cut=cut)
        pts=compact(tst)
        Path(f'test-{seed}.json').write_text(json.dumps(pts,separators=(',',':'))+'\n')
        test=base.metrics(tst,cut)
        result['fits'][seed]=dict(epoch=ep,trainable=sum(p.numel() for p in head.parameters()),dev=history,test=test)
        print('test',seed,test,flush=True)
    Path('RESULTS.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__': main()
