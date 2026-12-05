"""Matched causal pretraining for the native COG and GQA BUILD-004 readers."""
import argparse, hashlib, json, math, re, time
from pathlib import Path
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer
from reader import confirm, sha, split, QUOREF_SHA, TOKENIZER_SHA
from model import fit, Model, count

def texts(rows):
    for doc in rows:
        for par in doc['paragraphs']:
            yield par['context']

def intake(archive, tok, length):
    train, dev = list(texts(split(archive, 'train'))), list(texts(split(archive, 'dev')))
    def grams(s):
        w = re.findall(r"\w+", s.casefold())
        return (hashlib.blake2b(" ".join(w[i:i+32]).encode(),digest_size=16).digest() for i in range(len(w)-31))
    held = {g for s in dev for g in grams(s)}
    keep, dropped = [], []
    for s in dict.fromkeys(train):
        if any(g in held for g in grams(s)):
            dropped.append(sha(s.encode()))
        else:
            ids = tok.encode(s, add_special_tokens=False).ids
            if len(ids) > length:
                keep.append((sha(s.encode()),ids))
    confirm(len(keep) >= 1000, 'Insufficient nonoverlapping passages')
    manifest = dict(eligible_passages=len(keep), tokens=sum(len(x) for _,x in keep),
                    source_passages=len(train), unique_passages=len(set(train)),
                    filtered_overlap_hashes=dropped, manifest=sha(json.dumps([h for h,_ in keep]).encode()),
                    overlap='any exact normalized 32-word shingle against DEV; excludes whole TRAIN paragraph')
    return [s for _,s in keep], manifest

def batches(rows, seed, batch, length, updates):
    r = torch.Generator().manual_seed(seed+381)
    for _ in range(updates):
        draws = [(i,int(torch.randint(len(rows[i])-length,(1,),generator=r))) for i in
                 torch.randint(len(rows),(batch,),generator=r).tolist()]
        yield torch.tensor([rows[i][j:j+length+1] for i,j in draws]), draws

def main():
    p=argparse.ArgumentParser()
    for a in ('archive','tokenizer','out'): p.add_argument(a,type=Path)
    p.add_argument('--preflight',action='store_true')
    p.add_argument('--seed',type=int,default=17)
    p.add_argument('--steps',type=int,default=2400)
    a=p.parse_args()
    confirm(a.preflight or torch.cuda.is_available(),'CUDA required for a research fit')
    confirm(sha(a.archive.read_bytes())==QUOREF_SHA,'incorrect Quoref archive')
    ts=a.tokenizer.read_bytes()
    confirm(sha(ts)==TOKENIZER_SHA,'incorrect tokenizer')
    tok=Tokenizer.from_str(ts.decode()); length=160; batch=16
    rows,manifest=intake(a.archive,tok,length)
    a.out.mkdir(parents=True,exist_ok=True); torch.set_num_threads(2)
    device='cpu' if a.preflight else 'cuda'
    steps=1 if a.preflight else a.steps
    bf16=device=='cuda' and torch.cuda.is_bf16_supported()
    logs={}
    for arm in ('free','gqa'):
        dest=a.out/f'{arm}-{a.seed}.pt'
        confirm(a.preflight or not dest.exists(),'checkpoint already exists')
        cfg,_=fit(1700000,96,arm)
        torch.manual_seed(a.seed)
        m=Model(cfg).to(device)
        opt=torch.optim.AdamW(m.parameters(),lr=3e-4,weight_decay=.01)
        if device=='cuda': torch.cuda.synchronize()
        t=time.monotonic(); h=hashlib.sha256()
        for step,(x,draw) in enumerate(batches(rows,a.seed,batch,length,steps),1):
            h.update(json.dumps(draw).encode())
            x=x[:1] if a.preflight else x
            x=x.to(device)
            with torch.autocast(device,dtype=torch.bfloat16,enabled=bf16):
                z=m(x[:,:-1])
                loss=F.cross_entropy(z.flatten(0,1).float(),x[:,1:].flatten())
            confirm(torch.isfinite(loss).item(),'nonfinite loss')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if step==1 or step%100==0 or step==steps:
                print(json.dumps(dict(phase='causal-preflight' if a.preflight else 'causal-pretrain',arm=arm,step=step,loss=float(loss.detach()))),flush=True)
        if device=='cuda': torch.cuda.synchronize()
        details=dict(arm=arm,seed=a.seed,smoke=a.preflight,steps=steps,batch=1 if a.preflight else batch,
                     targets=steps*(1 if a.preflight else batch)*length,params=count(m),data=manifest,
                     draws=h.hexdigest(),seconds=time.monotonic()-t,bf16=bf16)
        logs[arm]=details
        if not a.preflight:
            tmp=dest.with_suffix('.tmp')
            torch.save(dict(config=cfg.__dict__,model=m.state_dict(),run=details),tmp)
            tmp.replace(dest)
    confirm(len({v['draws'] for v in logs.values()})==1,'unmatched draws')
    (a.out/('PREFLIGHT.json' if a.preflight else 'PRETRAIN.json')).write_text(json.dumps(logs,indent=2)+'\n')
if __name__=='__main__': main()
