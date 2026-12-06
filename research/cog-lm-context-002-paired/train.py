"""Native TRI contextual-writer paired development run; GPU only."""
import argparse, hashlib, inspect, json, math, os, textwrap, time, types
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import tri_parent as tri

def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def dump(p,obj):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2)+'\n')
    tmp.replace(p)

def patch(model):
    raw=Path(tri.__file__).read_bytes()
    if hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()!='5a0602df385663a169e853847c09a1fbe16cb914':
        raise ValueError('Wrong TRI parent')
    code=textwrap.dedent(inspect.getsource(tri.Native.forward))
    old=('k=F.normalize(self.address(u),dim=-1);q=F.normalize(self.readaddr(u),dim=-1)\n'
         '    v=self.payload(u).tanh();gb=self.write(u).squeeze(-1).sigmoid().square()*role[...,0]')
    new=('write_input=u+0.5*r\n'
         '    k=F.normalize(self.address(write_input),dim=-1);q=F.normalize(self.readaddr(u),dim=-1)\n'
         '    v=self.payload(write_input).tanh();gb=self.write(write_input).squeeze(-1).sigmoid().square()*role[...,0]')
    if code.count(old)!=1:raise ValueError('Unexpected writer seam')
    scope={}
    exec(compile(code.replace(old,new),'context_writer','exec'),vars(tri),scope)
    model.blocks[0].forward=types.MethodType(scope['forward'],model.blocks[0])
    return model

def model_for(seed,arm):
    if arm not in ('native','context'):raise ValueError(arm)
    model=tri.build('17m','H'*12,seed)
    return patch(model) if arm=='context' else model

def model_id(model):
    h=hashlib.sha256()
    for k,v in model.state_dict().items():
        h.update(k.encode()+b'\x00');h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def read_docs(path):
    out={}
    with path.open() as f:
        for line in f:
            r=json.loads(line)
            if r['id'] in out:raise ValueError('Repeated document')
            out[r['id']]=r['text'].encode('utf8')
    return out

def byte_batch(pool,rows,starts,length,device):
    b=b''.join(pool[j][o:o+length+1] for j,o in zip(rows,starts,strict=True))
    return torch.tensor(np.frombuffer(b,dtype=np.uint8).astype(np.int64).reshape(-1,length+1),device=device)

def ce(z,y):
    return F.cross_entropy(z.flatten(0,1).float(),y.flatten())

@torch.inference_mode()
def evaluate(model,dev,device):
    model.eval(); records=[]
    for k,data in dev.items():
        if len(data)<1025:raise RuntimeError('Inadequate dev article')
        n=len(data)-1; end=1024
        # Fixed start-of-document window. The final 128 target bytes coincide.
        x=torch.tensor([list(data[:end+1])],device=device)
        z=model(x[:,:-1]); full=ce(z,x[:,1:]).item()
        _,st=model(x[:,:512],carry=True)
        carry,_=model(x[:,512:-1],state=st,carry=True)
        reset=model(x[:,512:-1])
        tgt=x[:,-128:]
        records.append(dict(id=k,available_targets=n,scored_targets=end,
             nll=full,carried_tail_nll=ce(carry[:,-128:],tgt).item(),reset_tail_nll=ce(reset[:,-128:],tgt).item(),
             chunk_error=(z[:,512:]-carry).abs().max().item()))
    return records

def main(a):
    if not torch.cuda.is_available():raise RuntimeError('GPU required')
    torch.set_float32_matmul_precision('high')
    torch.set_num_threads(2)
    device='cuda'; m=json.loads(a.manifest.read_text())
    for k in ('train','dev'):
        if digest(getattr(a,k))!=m[k]['sha256']:raise ValueError(f'{k} hash mismatch')
    train,dev=read_docs(a.train),read_docs(a.dev)
    if set(train)&set(dev) or len(dev)!=60:raise ValueError('Wrong split')
    length=512;batch=8;steps=1200
    pool=[x for x in train.values() if len(x)>length]
    rng=np.random.default_rng(a.seed)
    weight=np.asarray([len(x)-length for x in pool],dtype=np.float64);weight/=weight.sum()
    rows=rng.choice(len(pool),size=(steps,batch),p=weight)
    starts=np.asarray([[rng.integers(len(pool[j])-length) for j in rr] for rr in rows])
    draw=hashlib.sha256(np.stack([rows,starts]).astype('<i8').tobytes()).hexdigest()
    model=model_for(a.seed,a.arm)
    initial=model_id(model); model=model.to(device)
    a.out.mkdir(parents=True,exist_ok=True)
    lock=a.out/'RUN.lock'; fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600);os.close(fd)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,betas=(.9,.95),weight_decay=.01,fused=True)
    receipt=dict(stage='paired_wikitext_dev',arm=a.arm,seed=a.seed,params=tri.count(model),steps=steps,
                 nominal_targets=steps*batch*length,train_windows=len(pool),dev_articles=len(dev),
                 torch=str(torch.__version__),precision='FP32 high matmul',gpu=torch.cuda.get_device_name(),
                 initial_sha256=initial,draw_sha256=draw,train_sha256=m['train']['sha256'],dev_sha256=m['dev']['sha256'])
    dump(a.out/'START.json',receipt)
    print('START',json.dumps(receipt),flush=True)
    model.train(); torch.cuda.synchronize(); t=time.perf_counter()
    for i in range(1,steps+1):
        lr=.001*min(i/100,1.) if i<=100 else .001*(.1+.9*(1+math.cos(math.pi*(i-100)/(steps-100)))/2)
        for g in opt.param_groups:g['lr']=lr
        x=byte_batch(pool,rows[i-1],starts[i-1],length,device)
        opt.zero_grad(set_to_none=True)
        loss=ce(model(x[:,:-1]),x[:,1:])
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if i==1 or i%100==0:
            ev=dict(arm=a.arm,step=i,nll=loss.item(),grad=grad.item(),seconds=time.perf_counter()-t)
            with (a.out/'TRACE.jsonl').open('a') as f:f.write(json.dumps(ev)+'\n')
            print('OPTIMIZER_STEP',json.dumps(ev),flush=True)
    torch.cuda.synchronize();receipt['train_seconds']=time.perf_counter()-t
    ck=a.out/'weights.pt'
    torch.save(dict(model=model.state_dict(),seed=a.seed,arm=a.arm,steps=steps),ck)
    receipt['checkpoint_sha256']=digest(ck)
    receipt['development']=evaluate(model,dev,device)
    dump(a.out/'COMPLETE.json',receipt)
    print('COMPLETE',a.arm,receipt['checkpoint_sha256'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('train','dev','manifest','out'):p.add_argument(k,type=Path)
    p.add_argument('--arm',required=True,choices=('native','context'));p.add_argument('--seed',type=int,default=9301)
    main(p.parse_args())
