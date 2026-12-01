"""COG-TRI-002: full-horizon staged next-byte training on exact WikiText-103."""
import argparse, hashlib, json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from model import build, count
from train import SCHEDULES, SEEDS, digest, atomic_save
HERE=Path(__file__).resolve().parent
T=768; B=16; MICRO=4; STEPS=8192; STAGE=1024
MANIFEST='2955e5b6e772cf4539615b0585c1b522f7cf168c3c8e47c95b29dc97dda40c35'
def corpus(root):
    sys.path.insert(0,str(HERE.parent/'math-repair-009'))
    import recover009
    m=recover009.corpus(root)
    assert digest(root/'manifest.json')==MANIFEST
    records=[json.loads((root/(s+'_documents.json')).read_text()) for s in ('train','dev')]
    assert not set(records[0]['titles'])&set(records[1]['titles'])
    assert not set(records[0]['hashes'])&set(records[1]['hashes'])
    for s in ('train','dev'):
        off=np.load(root/(s+'_offsets.npy'),allow_pickle=False)
        starts=np.load(root/(s+'_starts.npy'),allow_pickle=False)
        assert off[0]==0 and off[-1]==m[s]['bytes'] and np.all(np.diff(off)>0)
        idx=np.searchsorted(off,starts,side='right')-1
        assert np.all(starts+T<off[idx+1])
    return m
def order(root,seed):
    starts=np.load(root/'train_starts.npy',allow_pickle=False)
    return np.random.Generator(np.random.PCG64(seed+900090)).permutation(starts)[:B*STEPS].reshape(STEPS,B)
def init(seed,arm):
    m=build('1.7m',arm,seed)
    # Independently seed the common frontend so its exact values do not depend on schedule.
    g=torch.Generator().manual_seed(seed+8801)
    with torch.no_grad():
        m.emb.weight.copy_(torch.randn(m.emb.weight.shape,generator=g)*.02)
        for name,p in m.local.named_parameters():
            g=torch.Generator().manual_seed(seed+8802+int(hashlib.sha256(name.encode()).hexdigest()[:8],16))
            if p.ndim==2:p.copy_(torch.randn(p.shape,generator=g)/math.sqrt(p.shape[1]))
            elif name.endswith('weight'):p.fill_(1.)
            else:p.zero_()
    return m
def frontend_hash(m):
    h=hashlib.sha256(m.emb.weight.detach().numpy().tobytes())
    for k,v in m.local.state_dict().items():h.update(k.encode());h.update(v.detach().numpy().tobytes())
    return h.hexdigest()
def lr(i):
    return .003*(i+1)/200 if i<200 else .003*(.1+.45*(1+math.cos(math.pi*(i-200)/(STEPS-1-200))))
@torch.inference_mode()
def evaluate(m,data,off):
    m.eval();loss=0.;correct=0;total=0
    # Cover every within-document next-byte target exactly once; no padded targets counted.
    windows=[(p,min(T,int(b)-1-p)) for a,b in zip(off[:-1],off[1:]) for p in range(int(a),int(b)-1,T)]
    for i in range(0,len(windows),MICRO):
        group=windows[i:i+MICRO];length=max(n for _,n in group)
        x=np.zeros((len(group),length),dtype=np.int64);y=np.full_like(x,-100)
        for j,(p,n) in enumerate(group):x[j,:n]=data[p:p+n];y[j,:n]=data[p+1:p+n+1]
        x=torch.from_numpy(x);y=torch.from_numpy(y);z=m(x)
        loss+=float(F.cross_entropy(z.flatten(0,1),y.flatten(),ignore_index=-100,reduction='sum'))
        mask=y!=-100;correct+=int(((z.argmax(-1)==y)&mask).sum());total+=int(mask.sum())
    assert total==len(data)-(len(off)-1)
    return {'bpb':loss/total/math.log(2),'accuracy':correct/total,'targets':total}
def main():
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=SCHEDULES,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--stage',type=int,choices=range(1,9),required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--prior',type=Path);p.add_argument('--threads',type=int,default=4);a=p.parse_args()
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    assert not a.out.exists();a.out.mkdir(parents=True)
    corpus(a.data);train=np.memmap(a.data/'train.bin',dtype=np.uint8,mode='r');dev=np.memmap(a.data/'dev.bin',dtype=np.uint8,mode='r');off=np.load(a.data/'dev_offsets.npy',allow_pickle=False)
    positions=order(a.data,a.seed);np.save(a.out/'order.npy',positions)
    m=init(a.seed,a.arm)
    lock=dict(arm=a.arm,seed=a.seed,config=vars(m.cfg),parameters=count(m),frontend_sha256=frontend_hash(m),data=MANIFEST,order_sha256=hashlib.sha256(positions.tobytes()).hexdigest(),sources={n:digest(HERE/n) for n in ('model.py','train.py','train_staged.py')},torch=str(torch.__version__),numpy=np.__version__,steps=STEPS,batch=B,micro=MICRO,context=T,threads=a.threads,optimizer='AdamW .9 .95; wd .1 matrices; clip 1',lr_peak=.003,warmup=200)
    (a.out/'lock.json').write_text(json.dumps(lock,indent=2))
    opt=torch.optim.AdamW([{'params':[v for v in m.parameters() if v.ndim>=2],'weight_decay':.1},{'params':[v for v in m.parameters() if v.ndim<2],'weight_decay':0}],lr=.003,betas=(.9,.95))
    start=(a.stage-1)*STAGE;end=a.stage*STAGE
    if start:
        assert a.prior is not None
        r=json.loads((a.prior/'result.json').read_text());cp=a.prior/'checkpoint.pt'
        assert r['stage']==a.stage-1 and r['step']==start and r['stage_complete'] and r['checkpoint_sha256']==digest(cp) and r['lock']==lock
        c=torch.load(cp,map_location='cpu',weights_only=True);assert c['lock']==lock and c['step']==start
        m.load_state_dict(c['weights']);opt.load_state_dict(c['optimizer']);torch.set_rng_state(c['rng'])
    else:assert a.prior is None
    def save(step):
        f=a.out/'checkpoint.pt';atomic_save(dict(weights=m.state_dict(),optimizer=opt.state_dict(),step=step,lock=lock,rng=torch.get_rng_state()),f)
        (a.out/'checkpoint.sha256').write_text(digest(f)+'\n')
    for i in range(start,end):
        now=time.monotonic();m.train();opt.zero_grad(set_to_none=True)
        for group in opt.param_groups:group['lr']=lr(i)
        loss_total=0.
        for j in range(0,B,MICRO):
            idx=positions[i,j:j+MICRO,None]+np.arange(T+1)[None,:];q=torch.from_numpy(np.asarray(train[idx],dtype=np.int64))
            loss=F.cross_entropy(m(q[:,:-1]).reshape(-1,256),q[:,1:].reshape(-1))
            assert torch.isfinite(loss);(loss/(B//MICRO)).backward();loss_total+=float(loss.detach())/(B//MICRO)
        grad=torch.nn.utils.clip_grad_norm_(m.parameters(),1.);assert torch.isfinite(grad);opt.step()
        row=dict(step=i+1,targets=(i+1)*B*T,train_bpb=loss_total/math.log(2),grad_norm=float(grad),clipped=bool(grad>1),lr=lr(i),seconds=time.monotonic()-now)
        with (a.out/'trace.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        if (i+1)%128==0:
            save(i+1);print(json.dumps(row),flush=True)
    d=evaluate(m,dev,off);save(end)
    c=torch.load(a.out/'checkpoint.pt',map_location='cpu',weights_only=True)
    assert c['step']==end and c['lock']==lock and all(torch.equal(v,c['weights'][k]) for k,v in m.state_dict().items())
    result=dict(stage=a.stage,stage_complete=True,full_horizon_complete=end==STEPS,step=end,targets=end*B*T,stage_targets=STAGE*B*T,dev=d,lock=lock,checkpoint_sha256=digest(a.out/'checkpoint.pt'),reload_verified=True)
    (a.out/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
if __name__=='__main__':main()
