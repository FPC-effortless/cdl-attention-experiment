"""Full next-byte pretraining on explicit disjoint byte streams. No query-only loss."""
import argparse, hashlib, json, math, os, time
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from model import SCALES, build, count

SCHEDULES=('HHHHHHHH','UUUUUUUU','AAAAAAAA','RRRRRRRR','HHUAHHUA','HUHAHUHA','AHHUAHHU','HUAHHUHA','HHHUHHUA','HUHUHUHA','HUUAHUUA','HUAAHUHA','HUAAHUAA','HHAAHHAA','UUAAUUAA','HHUUHHUU')
SEEDS=(9301,9311,9329)
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def stream(p):return np.memmap(p,dtype=np.uint8,mode='r')
def batch(data,b,t,seed,step,sub,device):
    assert len(data)>t+1
    rng=np.random.default_rng(np.random.SeedSequence([seed,step,sub]))
    starts=rng.integers(0,len(data)-t,size=b)
    q=np.asarray(data[starts[:,None]+np.arange(t+1)[None,:]],dtype=np.int64)
    q=torch.from_numpy(q).to(device)
    return q[:,:-1].contiguous(),q[:,1:].contiguous()

def atomic_save(obj,path):
    tmp=path.with_suffix('.tmp');torch.save(obj,tmp);os.replace(tmp,path)

def main():
    p=argparse.ArgumentParser();p.add_argument('--scale',choices=SCALES,default='1.7m');p.add_argument('--schedule')
    for name in ('train','dev','out'):p.add_argument('--'+name,required=True)
    p.add_argument('--steps',type=int,required=True);p.add_argument('--seed',type=int,default=9301)
    p.add_argument('--batch',type=int,default=16);p.add_argument('--seq',type=int,default=512);p.add_argument('--accum',type=int,default=1)
    p.add_argument('--lr',type=float,default=.001);p.add_argument('--warmup',type=int,default=200);p.add_argument('--eval-every',type=int,default=500);p.add_argument('--eval-batches',type=int,default=32)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu');p.add_argument('--bf16',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--threads',type=int,default=2)
    a=p.parse_args();assert min(a.steps,a.batch,a.seq,a.accum,a.eval_every,a.eval_batches)>0
    assert a.lr>0 and a.warmup>=0;torch.set_num_threads(a.threads);device=torch.device(a.device)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);ck=out/'checkpoint.pt';trace=out/'trace.jsonl'
    train,dev=stream(a.train),stream(a.dev);hashes={'train':digest(a.train),'dev':digest(a.dev)};assert hashes['train']!=hashes['dev']
    m=build(a.scale,a.schedule,a.seed).to(device);receipt={'config':asdict(m.cfg),'parameters':count(m),'scale':a.scale,'seed':a.seed,'data_sha256':hashes,'data_bytes':{'train':len(train),'dev':len(dev)},'implementation_sha256':digest(Path(__file__).with_name('model.py')),'trainer_sha256':digest(__file__),'steps':a.steps,'batch':a.batch,'seq':a.seq,'accum':a.accum,'lr':a.lr,'warmup':a.warmup,'eval_every':a.eval_every,'eval_batches':a.eval_batches,'device':a.device,'bf16':a.bf16,'torch':str(torch.__version__)}
    opt=torch.optim.AdamW([{'params':[v for v in m.parameters() if v.ndim>=2],'weight_decay':.1},{'params':[v for v in m.parameters() if v.ndim<2],'weight_decay':0}],lr=a.lr,betas=(.9,.95));start=0;history=[]
    if a.resume:
        d=torch.load(ck,map_location='cpu',weights_only=True);assert d['receipt']==receipt
        m.load_state_dict(d['weights']);opt.load_state_dict(d['optimizer']);start=d['step'];history=d['history'];torch.set_rng_state(d['cpu_rng']);
        if device.type=='cuda':torch.cuda.set_rng_state_all(d['cuda_rng'])
    else:assert not ck.exists(),'use --resume or another output directory'
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    def evaluate():
        m.eval();total=0.
        with torch.inference_mode():
            for j in range(a.eval_batches):
                x,y=batch(dev,a.batch,a.seq,81039,0,j,device)
                with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=a.bf16):
                    total+=F.cross_entropy(m(x).reshape(-1,256),y.reshape(-1)).float().item()
        return total/a.eval_batches/math.log(2)
    for step in range(start,a.steps):
        t0=time.monotonic();m.train();opt.zero_grad(set_to_none=True)
        frac=min(1.,(step+1)/max(1,a.warmup));decay=.1+.9*(1+math.cos(math.pi*max(0,step-a.warmup)/max(1,a.steps-a.warmup)))/2
        for group in opt.param_groups:group['lr']=a.lr*frac*decay
        loss_total=0.
        for j in range(a.accum):
            x,y=batch(train,a.batch,a.seq,a.seed+77191,step,j,device)
            with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=a.bf16):
                loss=F.cross_entropy(m(x).reshape(-1,256),y.reshape(-1))
            assert torch.isfinite(loss);(loss/a.accum).backward();loss_total+=float(loss.detach())/a.accum
        norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.);assert torch.isfinite(norm);opt.step()
        row={'step':step+1,'scored_bytes':(step+1)*a.batch*a.seq*a.accum,'train_bpb':loss_total/math.log(2),'grad_norm':float(norm),'seconds':time.monotonic()-t0,'lr':opt.param_groups[0]['lr']}
        if (step+1)%a.eval_every==0 or step+1==a.steps:
            row['dev_bpb']=evaluate();history.append(row)
            atomic_save({'weights':m.state_dict(),'optimizer':opt.state_dict(),'step':step+1,'history':history,'receipt':receipt,'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if device.type=='cuda' else []},ck)
            (out/'checkpoint.sha256').write_text(digest(ck)+'\n');print(json.dumps(row),flush=True)
        with open(trace,'a') as f:f.write(json.dumps(row)+'\n')
if __name__=='__main__':main()
