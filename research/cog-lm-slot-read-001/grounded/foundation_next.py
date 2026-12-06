"""COG-LM-FOUNDATION-002: matched continuation from exact final optimizer states."""
import argparse, hashlib, json, math, statistics, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import foundation as f
import grounded_train as g
import curve as c
import tri_parent as tri

ARMS=('cog','attention')
PLAN=(300,900,1600,2400)
SEED=64331
PINS={'cog':'1d6625fa1b1f1cbb3c7ea69a2c615df4c69e597a6894aa21da28b7c014dccb3b','attention':'26cdb06b5bd8500471dbf68b2c05ace2f7d585f7766ebeb023ea781bfffb2e23'}
DRAW='983e7b8a93f2823546fed37acb53201a1459bf9b22b55d340c7d6155f2d71d24'
CODE='022e3b5e78247731529e0b1217cbb58e1ecb99dff9e98e7d2995f9b2ba612be1'

def hash_draw(d):
    return hashlib.sha256(np.asarray(d,dtype='<i8').tobytes()).hexdigest()

def next_draw(pool):
    length=np.array([len(x)-f.L for _,x in pool],dtype=np.int64)
    mass=length/length.sum()
    r=np.random.default_rng(9301)
    original=r.choice(len(pool),p=mass,size=(1200,f.B))
    positions=np.asarray([[r.integers(length[i]) for i in row] for row in original])
    assert hashlib.sha256(np.stack([original,positions]).astype('<i8').tobytes()).hexdigest()=='856f1268b130550e3e5fb11b3504ebb346235553bc9ed0ed658f1b569b981dca'
    first=f.batches(pool);assert hash_draw(first)==DRAW
    blocked=set(zip(original.ravel(),positions.ravel()))|set(first)
    got=[]; rr=np.random.default_rng(SEED)
    while len(got)<PLAN[-1]*f.B:
        for i in rr.choice(len(pool),p=mass,size=4096):
            pair=(int(i),int(rr.integers(length[i])))
            if pair in blocked:continue
            blocked.add(pair);got.append(pair)
            if len(got)==PLAN[-1]*f.B:break
    return got

def run(a):
    torch.set_num_threads(2)
    assert a.device=='cpu' if a.smoke else a.device=='cuda' and torch.cuda.is_available()
    a.out.mkdir(parents=True,exist_ok=True)
    packed=a.packed
    if not packed:packed,_=f.stage(a.out)
    ds={k:g.sha(packed/(k+'.jsonl')) for k in ('train','dev')}
    assert ds=={'train':'3347bf23ce03e788044f237434fc41af369734532c64a8cc9186a2d62681c273','dev':'002f9dcb30fb812c98673b1d2430ce22203f72239004359d4d8c40a9f4fc37ca'}
    assert g.sha(Path(f.__file__))==CODE
    pool=[(k,v) for k,v in f.docs(packed/'train.jsonl') if len(v)>f.L]
    dev=f.docs(packed/'dev.jsonl')
    assert len(dev)==60 and all(len(v)>=1025 for _,v in dev) and not set(dict(dev)).intersection(dict(pool))
    draw=next_draw(pool); assert len(draw)==PLAN[-1]*f.B
    meta=dict(protocol='COG-LM-FOUNDATION-002',source=g.sha(Path(__file__)),parents=PINS,prior_draw=DRAW,draw=hash_draw(draw),seed=SEED,plan=list(PLAN),data=ds,batch=f.B,window=f.L,optimizer='preserved AdamW; 8e-5 to 4e-5 cosine')
    c.emit('FOUNDATION2_PROTOCOL',json.dumps(meta),str(torch.__version__),a.device)
    for arm in ARMS:assert g.sha(a.parents/(arm+'-1800.pt'))==PINS[arm]
    torch.set_float32_matmul_precision('high' if a.device=='cuda' else 'highest')
    for limit in ((1,) if a.smoke else PLAN):
        for arm in ARMS:
            receipt=a.cache/'receipts'/arm/str(limit)
            dest=a.out/f'{arm}-{limit}.json'
            if not a.smoke and receipt.is_dir():
                try:
                    _,bb=c.persist(None,receipt,f'foundation2:receipt:{arm}:{limit}',read=True)
                    rec=json.loads(bb)
                    assert rec['meta']==meta and (rec['step'],rec['arm'])==(limit,arm)
                    g.put(dest,rec);continue
                except FileNotFoundError:pass
            saved=f.state(a.cache,arm) if not a.smoke else None
            if saved:
                assert saved['meta']==meta and saved['step']<=limit
                start=saved['step']
            else:
                saved=torch.load(a.parents/(arm+'-1800.pt'),map_location='cpu',weights_only=True)
                assert (saved['arm'],saved['step'],saved['meta']['code'],saved['meta']['draw'])==(arm,1800,CODE,DRAW)
                start=0
            m=tri.build('17m',('H' if arm=='cog' else 'A')*12,9301)
            m.load_state_dict(saved['model'],strict=True);m.to(a.device)
            opt=torch.optim.AdamW(m.parameters(),lr=8e-5,betas=(.9,.95),weight_decay=.01,fused=a.device=='cuda')
            opt.load_state_dict(saved['optimizer'])
            if a.smoke:
                for group in opt.param_groups:group['fused']=False
            if start==0:assert {int(v['step'].item()) for v in opt.state.values()}=={1800},arm
            del saved
            m.train();losses=[];t=time.monotonic()
            for step in range(start+1,limit+1):
                x=g.enc([pool[i][1][j:j+f.L+1] for i,j in draw[(step-1)*f.B:step*f.B]],a.device)
                for group in opt.param_groups:group['lr']=4e-5*(1+(1+math.cos(math.pi*(step-1)/(PLAN[-1]-1)))/2)
                opt.zero_grad(set_to_none=True)
                z=m(x[:,:-1]); loss=F.cross_entropy(z.flatten(0,1),x[:,1:].reshape(-1))
                loss.backward();grad=torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True)
                opt.step();losses.append(loss.item())
                if step==1 or step%120==0:c.emit('FOUNDATION2_STEP',arm,step,loss.item(),grad.item(),opt.param_groups[0]['lr'])
                if not a.smoke and step%120==0 and step<limit:
                    sha=f.save_state(a.out,a.cache,arm,step,meta,m,opt);c.emit('FOUNDATION2_ROLL',arm,step,sha)
            sec=time.monotonic()-t
            rows=f.measure(m,dev[:4] if a.smoke else dev,a.device)
            summary=dict(bpb=statistics.mean(r['bpb'] for r in rows),greedy32_exact=sum(r['greedy32_exact'] for r in rows),mean_prefix_bytes=statistics.mean(r['prefix_bytes'] for r in rows),n=len(rows))
            rec=dict(meta=meta,arm=arm,step=limit,from_step=start,training_seconds_this_segment=sec,mean_train_nll=statistics.mean(losses) if losses else None,params=f.num_params(m),device=torch.cuda.get_device_name() if a.device=='cuda' else 'CPU',rows=rows,summary=summary)
            if not a.smoke:
                if start==limit:
                    rec['checkpoint_sha256'],_=c.persist(None,a.cache/'weights'/arm/str(limit),f'foundation:{arm}:{limit}',read=True)
                else:
                    rec['checkpoint_sha256']=f.save_state(a.out,a.cache,arm,limit,meta,m,opt)
            g.put(dest,rec)
            if not a.smoke:
                sha,_=c.persist(dest,receipt,f'foundation2:receipt:{arm}:{limit}')
                c.emit('FOUNDATION2_RECEIPT',arm,limit,sha)
            c.emit('FOUNDATION2_EVAL',arm,limit,json.dumps(summary))
            del m,opt
    c.emit('FOUNDATION2_DONE')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('parents','out','cache'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--packed',type=Path)
    p.add_argument('--device',default='cuda',choices=['cuda','cpu'])
    p.add_argument('--smoke',action='store_true')
    run(p.parse_args())
