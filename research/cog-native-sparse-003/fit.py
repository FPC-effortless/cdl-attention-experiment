"""Paired native continuation; requires authenticated real token tapes and CUDA."""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from spars_transition import install,set_mix,route_penalty
from checkpoint_adapter import load_reference,sha,state_bytes

def setup(a):
    data=json.loads(a.manifest.read_text())
    if len({data[k]['sha256'] for k in ('train','dev')}) != 2:
        raise ValueError('train and dev must be distinct')
    if data['tokenizer']!='gpt2' or not data.get('document_split_provenance'):
        raise ValueError('need compatible tokenizer and audited document split')
    for k in ('train','dev'):
        if sha(getattr(a,k))!=data[k]['sha256']:raise ValueError(f'{k} hash mismatch')
    tapes=[np.load(getattr(a,k),mmap_mode='r',allow_pickle=False) for k in ('train','dev')]
    for x in tapes:
        if x.ndim!=1 or x.dtype.kind not in 'iu' or len(x)<a.length+2 or x.min()<0 or x.max()>=50257:
            raise ValueError('incorrect native token tape')
    return data,tapes
def batch(tape,starts,length):
    return torch.tensor(np.stack([tape[int(j):int(j)+length+1] for j in starts]).astype(np.int64),device='cuda')
def nll(model,x):
    z=model(x[:,:-1]);return F.cross_entropy(z.float().flatten(0,1),x[:,1:].flatten())
def main(a):
    if not torch.cuda.is_available():raise RuntimeError('CUDA required for continuation')
    if a.steps<300 or a.length<2 or a.batch<1:raise ValueError('invalid training budget')
    data,(train,dev)=setup(a)
    a.out.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(a.seed)
    starts=rng.integers(0,len(train)-a.length,(a.steps,a.batch));fixed=rng.integers(0,len(dev)-a.length,(64,a.batch))
    receipt=hashlib.sha256(starts.astype('<i8').tobytes()).hexdigest()
    for arm in ('dense','sparse'):
        model,init=load_reference(a.checkpoint)
        model=install(model).cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.01)
        torch.cuda.synchronize(); at=time.monotonic()
        for i,row in enumerate(starts,1):
            # End with half of the updates fully sparse. No dense branch then.
            mix=min(1.,2.*i/a.steps) if arm=='sparse' else 0.
            set_mix(model,mix)
            x=batch(train,row,a.length)
            opt.zero_grad(set_to_none=True)
            loss=nll(model,x)
            if arm=='sparse':loss=loss+.01*route_penalty(model)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
            if i==1 or i%50==0 or i==a.steps:
                event={'arm':arm,'step':i,'loss':float(loss.detach()),'mix':mix,
                       'train_draws':receipt,'hardware':torch.cuda.get_device_name()}
                if arm=='sparse':event['hard_fractions']=[b.ff.last_hard_fraction.tolist() for b in model.core.blocks]
                with (a.out/f'{arm}.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
                print(json.dumps(event),flush=True)
        torch.cuda.synchronize(); seconds=time.monotonic()-at
        model.eval()
        with torch.inference_mode():
            eval_nll=sum(float(nll(model,batch(dev,r,a.length))) for r in fixed)/len(fixed)
            _,state=model(batch(dev,fixed[0][:1],a.length)[:,:-1],carry=True)
        target=a.out/f'{arm}.pt'
        tmp=target.with_suffix('.tmp')
        torch.save(dict(architecture='cog040-trainable-spars-v1',model=model.state_dict(),active_groups=4,mix=mix,
                        seed=a.seed,steps=a.steps,params=sum(p.numel() for p in model.parameters()),
                        draws=receipt,token_targets=a.steps*a.length*a.batch,init=init,manifest=data,
                        eval_nll=eval_nll,carry=state_bytes(state),seconds=seconds),tmp);tmp.replace(target)
        print(f'saved {arm}: {sha(target)}',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('checkpoint','train','dev','manifest','out'):p.add_argument(k,type=Path)
    for k,v in dict(steps=1200,length=128,batch=8,seed=17).items():p.add_argument('--'+k,type=int,default=v)
    main(p.parse_args())
