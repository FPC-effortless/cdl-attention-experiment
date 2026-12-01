"""Matched causal LM training over immutable little-endian uint16 token streams.
Supply distinct train/validation streams, tokenizer and provenance manifest. No fallback data.
"""
import argparse, hashlib, json, math, os, time
from pathlib import Path
from dataclasses import asdict
import numpy as np
import torch
from torch.nn import functional as F
from model import Model,fit,SIZES,SCHEDULES

def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--size',type=int,choices=SIZES,required=True);p.add_argument('--arm',choices=SCHEDULES,required=True);p.add_argument('--seed',type=int,required=True)
    for k in ('train','valid','tokenizer','manifest','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--tokens',type=int,required=True);p.add_argument('--seq',type=int,default=512);p.add_argument('--batch',type=int,default=2);p.add_argument('--accum',type=int,default=8);p.add_argument('--lr',type=float,default=3e-4);p.add_argument('--warmup',type=float,default=.02);p.add_argument('--eval-every',type=int,default=200);p.add_argument('--eval-batches',type=int,default=16);p.add_argument('--checkpoint-every',type=int,default=200);p.add_argument('--resume',action='store_true');p.add_argument('--bf16',action='store_true');p.add_argument('--clip',type=float,default=1.0);a=p.parse_args()
    assert a.seq>0 and a.batch>0 and a.accum>0 and a.tokens>0 and a.eval_every>0 and a.checkpoint_every>0
    unit=a.seq*a.batch*a.accum;assert a.tokens%unit==0,'Exact budget must be divisible by seq*batch*accum';steps=a.tokens//unit
    config,n=fit(a.size,SIZES[a.size],a.arm);dev='cuda' if torch.cuda.is_available() else 'cpu';assert not a.bf16 or (dev=='cuda' and torch.cuda.is_bf16_supported()),'Requested BF16 GPU unavailable'
    torch.manual_seed(a.seed);torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    streams={k:np.memmap(getattr(a,k),mode='r',dtype='<u2') for k in ('train','valid')}
    assert len(streams['train'])>=a.tokens+1 and len(streams['valid'])>=a.eval_batches*a.batch*a.seq+1,'Insufficient unique token exposure; no implicit repeats'
    hashes={k:digest(getattr(a,k)) for k in ('train','valid','tokenizer','manifest')};assert hashes['train']!=hashes['valid'];assert all(int(x.max())<config.vocab for x in streams.values())
    identity=dict(config=asdict(config),params=n,seed=a.seed,hashes=hashes,source={k:digest(Path(__file__).parent/k) for k in ('model.py','train.py')},tokens=a.tokens,seq=a.seq,batch=a.batch,accum=a.accum,lr=a.lr,warmup=a.warmup,clip=a.clip,bf16=a.bf16,eval_batches=a.eval_batches,eval_every=a.eval_every,checkpoint_every=a.checkpoint_every,device=dev,torch_version=str(torch.__version__))
    a.out.mkdir(parents=True,exist_ok=True);cp=a.out/'checkpoint.pt';m=Model(config).to(dev);opt=torch.optim.AdamW(m.parameters(),lr=a.lr,betas=(.9,.95),weight_decay=.1);start=0
    if a.resume:
        ck=torch.load(cp,map_location='cpu',weights_only=False);assert ck['identity']==identity,'Resume identity mismatch';m.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);start=ck['step'];torch.set_rng_state(ck['rng']);
        if dev=='cuda':torch.cuda.set_rng_state_all(ck['cuda_rng'])
        log=a.out/'metrics.jsonl'
        if log.exists():
            lines=[ln for ln in log.read_text().splitlines() if json.loads(ln)['step']<=start];log.write_text('\n'.join(lines)+'\n' if lines else '')
    else:
        assert not cp.exists() and not (a.out/'metrics.jsonl').exists(),'Use --resume or a new output directory'
    (a.out/'identity.json').write_text(json.dumps(identity,indent=2))
    def batch(which,offset):
        rows=[np.asarray(streams[which][offset+j*a.seq:offset+(j+1)*a.seq+1],dtype=np.int64) for j in range(a.batch)];z=torch.from_numpy(np.stack(rows)).to(dev);return z[:,:-1],z[:,1:]
    def loss(x,y):
        with torch.autocast(device_type=dev,dtype=torch.bfloat16,enabled=a.bf16):z=m(x);return F.cross_entropy(z.flatten(0,1),y.flatten())
    def save(step):
        tmp=cp.with_suffix('.tmp');torch.save(dict(identity=identity,model=m.state_dict(),optimizer=opt.state_dict(),step=step,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if dev=='cuda' else []),tmp);os.replace(tmp,cp)
    @torch.no_grad()
    def evaluate():
        m.eval();total=sum(loss(*batch('valid',i*a.batch*a.seq)).item() for i in range(a.eval_batches))/a.eval_batches;m.train();return total
    for i in range(start,steps):
        t=time.perf_counter();warm=max(1,int(steps*a.warmup));factor=(i+1)/warm if i<warm else .1+.9*.5*(1+math.cos(math.pi*(i-warm)/max(1,steps-warm)))
        for pg in opt.param_groups:pg['lr']=a.lr*factor
        opt.zero_grad(set_to_none=True);trainloss=0.
        for j in range(a.accum):
            ell=loss(*batch('train',i*unit+j*a.batch*a.seq));assert torch.isfinite(ell);(ell/a.accum).backward();trainloss+=ell.item()/a.accum
        norm=torch.nn.utils.clip_grad_norm_(m.parameters(),a.clip if a.clip>0 else float('inf'),error_if_nonfinite=True);opt.step()
        if dev=='cuda':torch.cuda.synchronize()
        record=dict(step=i+1,target_tokens=(i+1)*unit,train_nll=trainloss,grad_norm=norm.item(),lr=a.lr*factor,train_seconds=time.perf_counter()-t)
        if (i+1)%a.eval_every==0 or i+1==steps:record['valid_nll']=evaluate()
        with (a.out/'metrics.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
        print(json.dumps(record),flush=True)
        if (i+1)%a.checkpoint_every==0 or i+1==steps:save(i+1)
    (a.out/'receipt.json').write_text(json.dumps(dict(identity=identity,completed_steps=steps,target_tokens=a.tokens,checkpoint_sha256=digest(cp),metrics_sha256=digest(a.out/'metrics.jsonl')),indent=2))

if __name__=='__main__':main()
